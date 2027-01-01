//! Safe RAII wrapper around `src/cuda/mod.cu`'s full-GPU non-blocking CUDA
//! pipeline (`#[cfg(feature = "cuda")]`).

use crate::{
    spec_tables::{FINGERPRINT as TABLES_FINGERPRINT, MAX_DIMENSION, MAX_SLICES},
    CudaStreamPriority, Error, FrameEncodeStats, SkipThresholds,
};
use std::{ffi::CStr, os::raw::c_char, ptr::NonNull};

#[repr(C)]
struct NanoH264CudaContext {
    _opaque: [u8; 0],
}

/// Narrow C ABI frame result mirroring `nano_h264::CudaFrameResult` in `src/cuda/types.cuh`.
#[repr(C)]
struct RawCudaFrameResult {
    annex_b_ptr: *const u8,
    slice_lens_ptr: *const u32,
    annex_b_len: u32,
    num_slices: u32,
    intra_mbs: u32,
    p_skip_mbs: u32,
    p_inter_mbs: u32,
    ipcm_mbs: u32,
    gmv_x: i16,
    gmv_y: i16,
    _pad: u32,
}

const _: () = {
    assert!(std::mem::size_of::<RawCudaFrameResult>() == 2 * std::mem::size_of::<*const u8>() + 32);
    assert!(
        std::mem::offset_of!(RawCudaFrameResult, annex_b_len)
            == 2 * std::mem::size_of::<*const u8>()
    );
    assert!(
        std::mem::offset_of!(RawCudaFrameResult, gmv_x)
            == 2 * std::mem::size_of::<*const u8>() + 24
    );
};

extern "C" {
    fn nano_h264_cuda_error_name(status: i32) -> *const c_char;
    fn nano_h264_cuda_error_string(status: i32) -> *const c_char;

    fn nano_h264_cuda_create(
        device_ordinal: i32,
        stream_priority_mode: i32,
        src_w: i32,
        src_h: i32,
        slice_rows: i32,
        initial_slice_slot_bytes: u32,
        force_pinned_dma: i32,
        expected_tables_fingerprint: u64,
        expected_result_size: usize,
        out_ctx: *mut *mut NanoH264CudaContext,
        out_stream_priority: *mut i32,
    ) -> i32;

    fn nano_h264_cuda_destroy(ctx: *mut NanoH264CudaContext);

    #[cfg(test)]
    fn nano_h264_cuda_slice_slot_bytes(ctx: *const NanoH264CudaContext) -> u32;

    fn nano_h264_cuda_input_planes(
        ctx: *mut NanoH264CudaContext,
        out_y: *mut *mut u8,
        out_u: *mut *mut u8,
        out_v: *mut *mut u8,
    ) -> i32;

    fn nano_h264_cuda_encode_idr(
        ctx: *mut NanoH264CudaContext,
        frame_num_mod16: u8,
        idr_pic_id: u16,
        qp: u8,
        out_result: *mut RawCudaFrameResult,
    ) -> i32;

    fn nano_h264_cuda_encode_inter(
        ctx: *mut NanoH264CudaContext,
        has_prior: i32,
        prior_x: i16,
        prior_y: i16,
        search_range: i16,
        skip_luma_sad: u32,
        skip_chroma_sad: u32,
        frame_num_mod16: u8,
        qp: u8,
        out_result: *mut RawCudaFrameResult,
    ) -> i32;

    #[cfg(test)]
    fn nano_h264_cuda_download_ref(
        ctx: *mut NanoH264CudaContext,
        out_y: *mut u8,
        out_u: *mut u8,
        out_v: *mut u8,
    ) -> i32;
}

fn format_cuda_status(op: &str, rc: i32) -> String {
    // SAFETY: `nano_h264_cuda_error_{name,string}` always return non-null static
    // NUL-terminated C strings from either `mod.cu` or `libcudart`.
    let (name, detail) = unsafe {
        let n_ptr = nano_h264_cuda_error_name(rc);
        let s_ptr = nano_h264_cuda_error_string(rc);
        let n = if n_ptr.is_null() {
            "cudaErrorUnknown".into()
        } else {
            CStr::from_ptr(n_ptr).to_string_lossy()
        };
        let s = if s_ptr.is_null() {
            "unknown CUDA error".into()
        } else {
            CStr::from_ptr(s_ptr).to_string_lossy()
        };
        (n, s)
    };
    format!("{op} failed: {name} ({detail}, status {rc})")
}

pub(crate) struct MutablePlanes<'a> {
    pub y: &'a mut [u8],
    pub u: &'a mut [u8],
    pub v: &'a mut [u8],
}

pub(crate) struct CudaEncodedSlices<'a> {
    pub annex_b: &'a [u8],
    pub slice_lens: &'a [u32],
    pub global_mv_px: (i16, i16),
    pub stats: FrameEncodeStats,
}

pub(crate) struct CudaSession {
    raw: NonNull<NanoH264CudaContext>,
    device_ordinal: u32,
    stream_priority: i32,
    luma_bytes: usize,
    chroma_bytes: usize,
    num_slices: u32,
}

// SAFETY: Each `NanoH264CudaContext` owns an isolated non-blocking `cudaStream_t`
// and private host/device allocations accessed exclusively via `&mut self`, and
// `CudaDeviceGuard` binds/restores `ctx->device_ordinal` around every CUDA call.
unsafe impl Send for CudaSession {}

// SAFETY: No `&self` method dereferences `self.raw` (shared getters read only
// immutable Rust value fields copied at creation); all FFI calls require `&mut self`,
// preserving Cargo additive-feature `Send + Sync` parity with `EncoderBackend::Simd`.
unsafe impl Sync for CudaSession {}

impl Drop for CudaSession {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was created by `nano_h264_cuda_create` and is dropped once.
        unsafe { nano_h264_cuda_destroy(self.raw.as_ptr()) };
    }
}

impl CudaSession {
    pub(crate) fn new(
        device_ordinal: u32,
        priority_mode: CudaStreamPriority,
        src_w: u32,
        src_h: u32,
        slice_rows: usize,
        #[cfg(test)] (initial_slice_slot_bytes, force_pinned_dma): (u32, bool),
    ) -> Result<Self, Error> {
        let dev_i32 = i32::try_from(device_ordinal).map_err(|_| {
            Error::InvalidConfig(format!("cuda_device ({device_ordinal}) exceeds i32::MAX"))
        })?;
        assert!(
            (2..=MAX_DIMENSION).contains(&src_w)
                && (2..=MAX_DIMENSION).contains(&src_h)
                && src_w % 2 == 0
                && src_h % 2 == 0
                && (1..=MAX_SLICES).contains(&slice_rows),
            "CudaSession preconditions violated ({src_w}x{src_h}, slice_rows={slice_rows})"
        );
        #[cfg(not(test))]
        let (initial_slice_slot_bytes, force_pinned_dma) = (0u32, false);
        // Bounds above guarantee `padded_w/h <= 4096`, `luma_bytes <= 16 MiB`, and `num_slices <= 256`.
        let mb_w = src_w.div_ceil(16) as usize;
        let mb_h = src_h.div_ceil(16) as usize;
        let luma_bytes = (mb_w * 16) * (mb_h * 16);
        let num_slices = mb_h.div_ceil(slice_rows) as u32;
        let prio_mode_i32 = match priority_mode {
            CudaStreamPriority::Lowest => 0,
            CudaStreamPriority::Normal => 1,
            CudaStreamPriority::Highest => 2,
        };
        let mut ptr: *mut NanoH264CudaContext = std::ptr::null_mut();
        let mut prio = 0i32;
        // SAFETY: Out-pointers are valid stack locals; dimensions, slice_rows, and
        // table fingerprint/result layout are validated on both sides of the FFI.
        let rc = unsafe {
            nano_h264_cuda_create(
                dev_i32,
                prio_mode_i32,
                src_w as i32,
                src_h as i32,
                slice_rows as i32,
                initial_slice_slot_bytes,
                i32::from(force_pinned_dma),
                TABLES_FINGERPRINT,
                std::mem::size_of::<RawCudaFrameResult>(),
                &mut ptr,
                &mut prio,
            )
        };
        if rc != 0 {
            return Err(Error::CudaError(format_cuda_status(
                &format!("nano_h264_cuda_create(device={device_ordinal}, {src_w}x{src_h})"),
                rc,
            )));
        }
        let raw = NonNull::new(ptr).ok_or_else(|| {
            Error::CudaError("nano_h264_cuda_create returned null context".into())
        })?;
        Ok(Self {
            raw,
            device_ordinal,
            stream_priority: prio,
            luma_bytes,
            chroma_bytes: luma_bytes / 4,
            num_slices,
        })
    }

    pub(crate) const fn device_ordinal(&self) -> u32 {
        self.device_ordinal
    }

    pub(crate) const fn stream_priority(&self) -> i32 {
        self.stream_priority
    }

    #[cfg(test)]
    pub(crate) fn slice_slot_bytes(&mut self) -> u32 {
        // SAFETY: `self.raw` is a live `NanoH264CudaContext` exclusively borrowed via `&mut self`.
        unsafe { nano_h264_cuda_slice_slot_bytes(self.raw.as_ptr()) }
    }

    /// Borrow the pinned (or Tegra zero-copy mapped) host input planes `(y, u, v)`
    /// for direct single-pass staging without an intermediate `PaddedFrame` buffer.
    pub(crate) fn input_planes_mut(&mut self) -> Result<MutablePlanes<'_>, Error> {
        let mut y_ptr: *mut u8 = std::ptr::null_mut();
        let mut u_ptr: *mut u8 = std::ptr::null_mut();
        let mut v_ptr: *mut u8 = std::ptr::null_mut();
        // SAFETY: `self.raw` is live and exclusively borrowed; out-pointers are valid stack locals.
        let rc = unsafe {
            nano_h264_cuda_input_planes(self.raw.as_ptr(), &mut y_ptr, &mut u_ptr, &mut v_ptr)
        };
        if rc != 0 || y_ptr.is_null() || u_ptr.is_null() || v_ptr.is_null() {
            return Err(Error::CudaError(
                "nano_h264_cuda_input_planes returned null plane pointer".into(),
            ));
        }
        // SAFETY: `y_ptr`, `u_ptr`, `v_ptr` point to disjoint, zero-initialized sub-ranges
        // of `ctx->h_cur` (`luma_bytes`, `chroma_bytes`, `chroma_bytes`), idle since the
        // previous stream synchronize and exclusively borrowed via `&mut self`.
        unsafe {
            Ok(MutablePlanes {
                y: std::slice::from_raw_parts_mut(y_ptr, self.luma_bytes),
                u: std::slice::from_raw_parts_mut(u_ptr, self.chroma_bytes),
                v: std::slice::from_raw_parts_mut(v_ptr, self.chroma_bytes),
            })
        }
    }

    pub(crate) fn encode_idr(
        &mut self,
        frame_num_mod16: u8,
        idr_pic_id: u16,
        qp: u8,
    ) -> Result<CudaEncodedSlices<'_>, Error> {
        let mut raw_res = RawCudaFrameResult {
            annex_b_ptr: std::ptr::null(),
            slice_lens_ptr: std::ptr::null(),
            annex_b_len: 0,
            num_slices: 0,
            intra_mbs: 0,
            p_skip_mbs: 0,
            p_inter_mbs: 0,
            ipcm_mbs: 0,
            gmv_x: 0,
            gmv_y: 0,
            _pad: 0,
        };
        // SAFETY: `self.raw` is live and exclusively borrowed; `raw_res` is a valid stack local.
        let rc = unsafe {
            nano_h264_cuda_encode_idr(
                self.raw.as_ptr(),
                frame_num_mod16,
                idr_pic_id,
                qp,
                &mut raw_res,
            )
        };
        if rc != 0 {
            return Err(Error::CudaError(format_cuda_status(
                "nano_h264_cuda_encode_idr",
                rc,
            )));
        }
        self.borrow_result(raw_res)
    }

    pub(crate) fn encode_inter(
        &mut self,
        prior_px: Option<(i16, i16)>,
        search_range: i16,
        skip_thresholds: SkipThresholds,
        frame_num_mod16: u8,
        qp: u8,
    ) -> Result<CudaEncodedSlices<'_>, Error> {
        let (has_prior, px, py) = match prior_px {
            Some((x, y)) => (1, x, y),
            None => (0, 0, 0),
        };
        let mut raw_res = RawCudaFrameResult {
            annex_b_ptr: std::ptr::null(),
            slice_lens_ptr: std::ptr::null(),
            annex_b_len: 0,
            num_slices: 0,
            intra_mbs: 0,
            p_skip_mbs: 0,
            p_inter_mbs: 0,
            ipcm_mbs: 0,
            gmv_x: 0,
            gmv_y: 0,
            _pad: 0,
        };
        // SAFETY: `self.raw` is live and exclusively borrowed; `raw_res` is a valid stack local.
        let rc = unsafe {
            nano_h264_cuda_encode_inter(
                self.raw.as_ptr(),
                has_prior,
                px,
                py,
                search_range,
                skip_thresholds.luma_sad,
                skip_thresholds.chroma_sad,
                frame_num_mod16,
                qp,
                &mut raw_res,
            )
        };
        if rc != 0 {
            return Err(Error::CudaError(format_cuda_status(
                "nano_h264_cuda_encode_inter",
                rc,
            )));
        }
        self.borrow_result(raw_res)
    }

    fn borrow_result(&mut self, raw: RawCudaFrameResult) -> Result<CudaEncodedSlices<'_>, Error> {
        let annex_b_len = raw.annex_b_len as usize;
        let num_slices = raw.num_slices as usize;
        if raw.annex_b_ptr.is_null()
            || raw.slice_lens_ptr.is_null()
            || raw.annex_b_len == 0
            || raw.num_slices != self.num_slices
            || !raw.slice_lens_ptr.is_aligned()
            || annex_b_len > isize::MAX as usize
        {
            return Err(Error::CudaError(format!(
                "CUDA encoder returned invalid frame result (annex_b_len={}, num_slices={}, expected_slices={})",
                raw.annex_b_len, raw.num_slices, self.num_slices
            )));
        }
        // SAFETY: `annex_b_ptr` and `slice_lens_ptr` are non-null, properly aligned,
        // bounded by `isize::MAX`, and point to stream-synchronized session-owned
        // buffers exclusively borrowed via `&mut self`.
        unsafe {
            Ok(CudaEncodedSlices {
                annex_b: std::slice::from_raw_parts(raw.annex_b_ptr, annex_b_len),
                slice_lens: std::slice::from_raw_parts(raw.slice_lens_ptr, num_slices),
                global_mv_px: (raw.gmv_x, raw.gmv_y),
                stats: FrameEncodeStats {
                    intra_mbs: raw.intra_mbs,
                    p_skip_mbs: raw.p_skip_mbs,
                    p_inter_mbs: raw.p_inter_mbs,
                    ipcm_mbs: raw.ipcm_mbs,
                },
            })
        }
    }

    #[cfg(test)]
    pub(crate) fn download_ref(&mut self, dst: &mut crate::simd::PaddedFrame) -> Result<(), Error> {
        assert!(
            dst.y.len() >= self.luma_bytes
                && dst.u.len() >= self.chroma_bytes
                && dst.v.len() >= self.chroma_bytes,
            "download_ref destination planes smaller than CUDA reference"
        );
        // SAFETY: `self.raw` is live and `dst.{y,u,v}` are verified large enough for
        // `(luma_bytes, chroma_bytes, chroma_bytes)` and stream-synchronized before return.
        let rc = unsafe {
            nano_h264_cuda_download_ref(
                self.raw.as_ptr(),
                dst.y.as_mut_ptr(),
                dst.u.as_mut_ptr(),
                dst.v.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(Error::CudaError(format_cuda_status(
                "nano_h264_cuda_download_ref",
                rc,
            )));
        }
        Ok(())
    }
}
