# `nano-h264`

*By Mecha Corporation · [Follow @mecha_corp on X](https://x.com/mecha_corp)*

`nano-h264` is a zero-dependency Rust + CUDA H.264 encoder for robotics on
**NVIDIA Jetson Orin Nano** and other GPUs without a hardware `NVENC` block.

[Watch the nano-h264 demo video](https://github.com/user-attachments/assets/17fe81d4-8081-4401-bdcd-06533f73b3c6)

On an Orin Nano, **a single 720p @ 30 fps software stream can burn over 50% of
a CPU core** (`58.6%` on `libvpx`, `31.8%` on `libx264 ultrafast`, and up to
`97%` at 1080p) — starving real-time control, SLAM, and perception on a 6-core
SoC. `nano-h264` cuts encoder CPU by **24×–45× vs `libx264 ultrafast`** and
**54×–78× vs `libvpx` VP8** (dropping 720p @ 30 fps to **`0.89%` of one core**,
and 1080p @ 30 fps to `1.57%` / `0.52 ms` CPU) by stripping out heavy visual
H.264 features real-time streams rarely need (no B-frames, CABAC, fractional-pel
RDO, or in-loop deblocking), optionally driving motion search with the robot's
IMU, and running the remaining pipeline on a low-priority CUDA stream — with a
bit-identical NEON/SSE2 CPU backend.

Because the output is standard **ITU-T H.264 Constrained Baseline
(`avc1.42E0..`)**, every standard receiver decodes it out of the box in
dedicated silicon — **WebRTC, WebCodecs, FFmpeg, VideoToolbox, NVDEC, VA-API,
DXVA, and MediaCodec** — with zero custom client code and zero reorder latency.

- **Built for Orin Nano & no-NVENC hosts:** Reclaims ARM CPU cores while
  encoding on a private `Lowest`-priority CUDA stream that stays out of the way
  of real-time GPU inference.
- **Zero Cargo dependencies (`rust-version = "1.85"`):** No runtime or
  build-time crate dependencies; 0-byte bit-identical `Simd` (NEON/SSE2/scalar)
  and `Cuda` (`sm_75+`) backends.
- **Stackable performance primitives:** Combine low-priority CUDA, zero-copy
  16-row `I420` band staging (skip intermediate YUYV/RGB buffers), IMU motion
  priors, staggered multi-camera keyframes, Annex-B / RTP / WebCodecs `avcC`
  framing, and optional framerate pacing where lower cadence is acceptable (for
  our robot teleop, dropping 720p from 30 fps software VP8 to 15 fps
  `nano-h264` CUDA brought total encoder CPU reduction to **130×**).

## Performance (Jetson Orin Nano, 25W Mode)

![Video encoding CPU cost on NVIDIA Jetson Orin Nano comparing libvpx VP8, libx264, and nano-h264](https://github.com/user-attachments/assets/7c243374-48ef-403f-a207-24a71ab3f248)

Measured on Jetson Orin Nano (`1.344 GHz` ARM Cortex-A78AE CPU, `918 MHz` Ampere
`sm_87` iGPU, `25W` power mode) on identical `150`-tick synthetic
`panning+motion` `I420` sequences (`nano-h264` via `--example bench_and_verify`;
`libx264` and `libvpx` via external `ffmpeg` rawvideo CLI runs at matched
resolutions, bitrates, and GOPs):

| Workload (`panning+motion`) | `nano-h264` (`Cuda`) CPU | `nano-h264` (`Cuda`) Wall | `nano-h264` (`Simd`) CPU | `libx264` `ultrafast+zl` CPU (1t–auto) | `libvpx` VP8 rt (`cpu-used=8`, 1t) CPU | CPU Reduction vs `libx264 uf` / `libvpx` |
|---|---:|---:|---:|---:|---:|---:|
| **1080p @ 30fps** (`4 Mbps`) | **`0.52 ms/f`** (`1.57%` 1-core) | `3.93 ms/f` | `12.59 ms/f` (`37.8%`) | `23.59 ms/f` (`70.8%`) | `32.27 ms/f` (`96.8%`) | **`45.4×` / `62.1×`** |
| **720p @ 30fps** (`2 Mbps`) | **`0.30 ms/f`** (`0.89%` 1-core) | `2.40 ms/f` | `5.45 ms/f` (`16.3%`) | `10.61 ms/f` (`31.8%`) | `19.53 ms/f` (`58.6%`) | **`35.4×` / `65.1×`** |
| **720p @ 15fps** (`1.5 Mbps`) | **`0.30 ms/f`** (`0.45%` 1-core) | `2.57 ms/f` | `4.87 ms/f` (`7.30%`) | `10.67 ms/f` (`16.0%`) | `23.28 ms/f` (`34.9%`) | **`35.6×` / `77.6×`** |
| **480p @ 15fps** (`1.5 Mbps`) | **`0.16 ms/f`** (`0.24%` 1-core) | `1.21 ms/f` | `1.66 ms/f` (`2.50%`) | `4.21 ms/f` (`6.32%`) | `10.52 ms/f` (`15.8%`) | **`26.3×` / `65.8×`** |
| **7-Stream Mix (`105 fps`)** | **`1.10 ms/tick`** (`1.65%` 1-core) | `8.18 ms/tick` | `10.75 ms/tick` (`16.1%`) | `25.88 ms/tick` (`38.8%`) | `59.02 ms/tick` (`88.5%`) | **`23.5×` / `53.7×`** |

*Notes: 7-Stream Mix = `1× 1280x720` + `3× 640x480` + `3× 212x120` @ 15 fps = 105
encoded fps; CPU `%` is percentage of one CPU core (`getrusage`). Single-stream
`--custom` runs and stream 0 of the 7-stream mix pass the synthetic pan
`MotionPrior` (not available to `libx264`/`libvpx`); `nano-h264` intentionally
trades peak compression efficiency for ultra-low CPU load and deterministic
low-latency framing.*

## Quickstart

Encode planar `I420` frames directly to Annex-B bytes (WebRTC / RTP / raw
`.h264`) or ISO/IEC 14496-15 `avcC` + `avc1` (WebCodecs / MP4):

```rust
use nano_h264::{
    ColorDescription, EncodeRequest, Encoder, EncoderBackend, EncoderConfig, Error, I420Planes,
};

fn main() -> Result<(), Error> {
    let config = EncoderConfig::new()
        .with_backend(EncoderBackend::Simd)
        .with_color(ColorDescription::BT601_LIMITED)
        .with_target_bitrate_bps(1_500_000)
        .with_fps(15);
    assert_eq!(config.rfc6381_codec_for(640, 480), Some("avc1.42E01F"));

    let mut encoder = Encoder::new(config)?;

    let y = vec![128u8; 640 * 480];
    let u = vec![128u8; 320 * 240];
    let v = vec![128u8; 320 * 240];
    let planes = I420Planes::contiguous(640, 480, &y, &u, &v);

    let au = encoder.encode(EncodeRequest::new(planes))?;
    assert!(au.is_keyframe);

    // Annex-B bytes and start-code-free NAL units (RFC 6184 RTP / raw .h264):
    assert!(au.annex_b.starts_with(&[0x00, 0x00, 0x00, 0x01]));
    assert!(au.nal_units().count() >= 3);

    // ISO/IEC 14496-15 `avcC` record + length-prefixed `avc1` sample (WebCodecs / MP4):
    let _codec = au.rfc6381_codec();
    let _avcc = au.avcc_description();
    let mut avc1_sample = Vec::new();
    au.write_avcc_sample(&mut avc1_sample);
    Ok(())
}
```

## Stacking Features for Real Workloads

`nano-h264`'s gains compound when you stack a few lightweight pieces together:
low-priority CUDA offload, zero-copy 16-row input conversion, staggered
keyframes across cameras, IMU motion priors, transport rate feedback, and —
where lower cadence fits your workload — framerate pacing (e.g., running 720p
teleop at 15 fps instead of 30 fps software VP8 cuts Orin Nano encoder CPU from
`58.6%` to `0.45%` of one core — a **130×** reduction — for under **4% iGPU
time** at `2.57 ms/frame` on a lowest-priority CUDA stream, or **12.3% iGPU
time** across all 7 streams / 105 fps).

### 1. Multi-Camera WebRTC / Robotics on Jetson Orin Nano

Stack `EncoderBackend::Cuda` + `CudaStreamPriority::Lowest` + per-camera IDR
stagger (`phase_offset`) + IMU `MotionPrior` + dynamic WebRTC
`RateControlTarget`:

```rust,no_run
use nano_h264::{
    ColorDescription, CudaStreamPriority, EncodeRequest, Encoder, EncoderBackend, EncoderConfig,
    Error, I420Planes, KeyframeSchedule, MotionPrior, RateControlMode, RateControlTarget,
};

fn setup_camera_stream(camera_index: u16) -> Result<(), Error> {
    let config = EncoderConfig::new()
        .with_backend(EncoderBackend::Cuda)
        .with_cuda_device(0)
        .with_cuda_stream_priority(CudaStreamPriority::Lowest)
        .with_color(ColorDescription::BT709_LIMITED)
        .with_rate_control(RateControlMode::bitrate(2_000_000, 28, 18, 42))
        .with_fps(30)
        // Spread periodic IDR refreshes across cameras so they never burst together:
        .with_keyframes(KeyframeSchedule::periodic(60, camera_index * 10))
        .with_slice_rows(3);

    let mut encoder = Encoder::new(config)?;
    let (y, u, v) = (
        vec![128u8; 1280 * 720],
        vec![128u8; 640 * 360],
        vec![128u8; 640 * 360],
    );

    // Seed global motion search from IMU yaw/pitch delta between exposures and
    // react to transport bandwidth estimates (e.g. WebRTC `EncodedRateControl`):
    let prior = MotionPrior::from_pinhole_angular_delta(520.0, 520.0, 0.02, 0.0, 128);
    let target = RateControlTarget::new(1_200_000, 30.0);
    let au = encoder.encode(
        EncodeRequest::new(I420Planes::contiguous(1280, 720, &y, &u, &v))
            .with_motion_prior(prior)
            .with_rate_control(Some(target)),
    )?;
    assert!(au.is_keyframe);
    Ok(())
}
```

**Transport integration:** Feed `au.annex_b` or start-code-free `au.nal_units()`
into any RFC 6184 RTP, WebRTC, or custom video pipeline. For example, upstream
`livekit` (`>= 0.13` / `libwebrtc >= 0.5`) accepts pre-encoded H.264 directly
via `NativeVideoSource::new_encoded` and `VideoEncoderBackend::PreEncoded`:

1. Publish with `VideoCodec::H264`, `VideoEncoderBackend::PreEncoded`, and
   `simulcast: false`.
2. Forward `source.take_keyframe_request()` → `with_force_keyframe` and
   `source.take_rate_control_request()` → `with_rate_control`.
3. Submit `au.annex_b` with `EncodedFrameType::Key` / `Delta` via
   `source.capture_encoded_frame`; if submission returns `false` or capture
   pauses, call `encoder.request_keyframe()`.

### 2. Zero-Copy 16-Row Band Staging (YUYV / RGB / NV12 / Depth)

Camera frames rarely arrive as `I420`. Instead of converting into a full-frame
intermediate `I420` buffer and copying it again into the encoder, write 16-row
L1-cached strips straight into the encoder's destination planes (`encode_planar_bands`
or fallible `try_encode_planar_bands`, which returns `BandEncodeError<E>`):

```rust
use nano_h264::{Encoder, EncoderConfig, Error, FrameOptions};

fn main() -> Result<(), Error> {
    let mut encoder = Encoder::new(EncoderConfig::new().with_constant_qp(28))?;
    let au = encoder.encode_planar_bands(640, 480, FrameOptions::new(), |band| {
        let (bw, cw) = (band.width() as usize, band.chroma_width() as usize);
        let (ys, us, vs) = (band.y_stride(), band.u_stride(), band.v_stride());
        for r in 0..(band.rows() as usize) {
            band.y[r * ys..r * ys + bw].fill(128);
        }
        for cr in 0..(band.chroma_rows() as usize) {
            band.u[cr * us..cr * us + cw].fill(128);
            band.v[cr * vs..cr * vs + cw].fill(128);
        }
    })?;
    assert!(au.is_keyframe);
    Ok(())
}
```

### 3. Crisp UI / Screen Capture or On-Demand WebRTC (PLI/FIR)

For synthetic UI, dashboards, or screen capture — or CPU-only hosts — combine
`SkipThresholds::LOSSLESS` (`0`-SAD skip so single-pixel edits stay sharp) with
`KeyframeSchedule::OnDemand` (IDR only on start, resize, or explicit PLI/FIR):

```rust
use nano_h264::{Encoder, EncoderConfig, Error, SkipThresholds};

fn main() -> Result<(), Error> {
    let config = EncoderConfig::new()
        .with_constant_qp(24)
        .with_keyframes_on_demand()
        .with_skip_thresholds(SkipThresholds::LOSSLESS);
    let _encoder = Encoder::new(config)?;
    Ok(())
}
```

## Configuration Reference (`EncoderConfig`)

| Knob | Default | Valid Range / Values | Purpose |
|---|---|---|---|
| `backend` | `EncoderBackend::Simd` | `Simd`, `Cuda` (`--features cuda`) | Compute backend (0-byte bit-identical output). |
| `cuda_device` | `0` | `0..=i32::MAX` | Scoped via RAII `cudaGetDevice`/`cudaSetDevice`. |
| `cuda_stream_priority` | `CudaStreamPriority::Lowest` | `Lowest`, `Normal`, `Highest` | Private non-blocking CUDA stream priority. |
| `color` | `ColorDescription::BT601_LIMITED` | `Bt601`/`Bt709`/`Unspecified` × `Limited`/`Full` | VUI colorimetry signaled in SPS. |
| `rate_control` | `Bitrate(1.5 Mbps, QP 28, 18..=42)` | `Bitrate` (`32 kbps..=240 Mbps`) or `ConstantQp` (`6..=50`) | Leaky-bucket adaptive QP or fixed QP. |
| `fps` | `15` | `1..=120` | Nominal ceiling for SPS `level_idc` and initial bit budget. |
| `keyframes` | `Periodic { interval: 30, phase_offset: 0 }` | `Periodic(1..=3600, offset)` or `OnDemand` | Periodic (staggerable across cameras) or PLI/FIR-only IDRs. |
| `slice_rows` | `3` | `1..=256` MB rows | Independent horizontal slices (`2..=4` balances RTP MTU & GPU parallelism). |
| `search_range_px` | `24` | `1..=64` px | Full-pel search radius around `(0, 0)` / GMV / `MotionPrior`. |
| `skip_thresholds` | `SkipThresholds::DEFAULT` (`512` / `224`) | `DEFAULT`, `LOSSLESS` (`0` / `0`), or `SkipThresholds::new` | `P_SKIP` luma/chroma SAD tolerance. |

## How It Works

1. **Zero-reorder, multi-slice Constrained Baseline (§7.3.2–7.3.3):**
   - Emits `profile_idc = 66` with `constraint_set0..2_flag = 1` (`42E0..`),
     automatic Table A-1 Level 3.1–5.2 selection (`avc1.42E01F`..`avc1.42E034`,
     checking `MaxFS`, `MaxMBPS`, and Baseline `MaxBR`), `pic_order_cnt_type = 2`,
     and VUI `max_num_reorder_frames = 0` / `max_dec_frame_buffering = 1` so
     decoders output every frame immediately.
   - Disables in-loop deblocking (`disable_deblocking_filter_idc = 1`) and
     splits pictures into fixed-height horizontal slices (`slice_rows`, default
     3 MB rows) to break cross-macroblock P-frame dependencies and expose
     slice-level GPU parallelism.

2. **IMU-seeded global motion estimation & §8.4.1.1 neighbor-seeded `P_SKIP`:**
   - Estimates full-frame integer displacement `(dx, dy)` using 4-band 1D row
     and column projections cross-checked against a `4x` luma thumbnail,
     optionally seeded by a `MotionPrior` (pinhole or equirectangular IMU
     angular delta).
   - Codes each slice's top row and left column as `P_L0_16x16` at
     `mv = (4*dx, 4*dy)` so interior macroblocks inherit `mvP = median(mvA, mvB, mvC)`
     under §8.4.1.1, collapsing stationary and panning backgrounds within
     `SkipThresholds` into `mb_skip_run` tokens.

3. **Closed-loop integer transforms & `I_PCM` safety fallback (§8.5, §7.3.5):**
   - Uses `P_SKIP`, `P_L0_16x16` (integer luma MVs + §8.4.2.2.2 eighth-pel
     bilinear chroma), `I_16x16`, and lossless `I_PCM` fallback whenever a
     quantized level exceeds `±2040` (§9.2.2 / §A.2.1) or a macroblock would
     exceed §A.3.1(h)'s `3,200`-bit ceiling.
   - Reconstructs reference planes in-loop with §8.5.10–8.5.12 inverse
     Hadamard/IDCT and Table 8-15 chroma `qP_C` scaling so encoder and decoder
     references never drift across long P-frame chains.

4. **Single-source tables & bit-identical `Simd` / `Cuda` backends:**
   - `EncoderBackend::Cuda` (`--features cuda`) runs staging, 1D projections,
     GMV search, warp-packed multi-MB P-frame search / wavefront IDR
     prediction, transforms, device-resident reference reconstruction, and
     32-lane warp-cooperative per-slice CAVLC + Annex-B emulation prevention
     entirely on the GPU, reading back only the compact `~10–50 KB` Annex-B
     bitstream (zero-copy mapped on integrated SoCs, pinned async DMA on
     discrete PCIe GPUs; zero `cudaMallocManaged`).
   - All ITU-T H.264 tables and bounds live once in `src/spec_tables.rs`, from
     which `build.rs` generates `$OUT_DIR/nano_h264_tables.cuh` with a
     compile-time `FINGERPRINT` checked on CUDA session creation.

## Tradeoffs & Scope

- **Constrained Baseline only:** No B-frames, CABAC, 10-bit, or interlaced
  coding — intentionally scoped to the universal low-latency subset supported by
  hardware WebRTC/WebCodecs decoders.
- **CPU & latency first:** Trades peak compression efficiency (no sub-pixel RDO
  or in-loop deblocking) to achieve `24×–78×` CPU reduction and sub-4 ms
  encode latency.
- **CUDA architecture floor:** `--features cuda` targets Turing `sm_75+` GPUs
  (Jetson Orin, RTX 20/30/40/50, A100/H100) with CUDA Toolkit `11.8+` for the
  default multi-arch fatbin. Older hosts use `EncoderBackend::Simd`.

## Building and Testing

When `--features cuda` is enabled, `build.rs` generates
`$OUT_DIR/nano_h264_tables.cuh` from `src/spec_tables.rs` and compiles
`src/cuda/mod.cu`, discovering the CUDA toolkit via:
- `NVCC` and `NVCC_CCBIN` (or `CUDA_PATH`, `CUDA_HOME`, `CUDA_ROOT`, `/usr/local/cuda`),
- `NANO_H264_CUDA_ARCH` (for example `87`, `8.7`, `sm_86`, or `86,87`; auto-detected
  via `nvidia-smi` on native builds when available, or `sm_75..sm_89` + `compute_89`
  PTX fallback when cross-compiling or when `nvidia-smi` is absent),
- `NANO_H264_CUDA_INCLUDE_DIR` and `NANO_H264_CUDA_LIB_DIR` (for hermetic builds).

```bash
# Run unit, doc, public-API, and FFmpeg decode parity tests
# (set NANO_H264_REQUIRE_FFMPEG=1 in CI to fail if `ffmpeg` is missing):
NANO_H264_REQUIRE_FFMPEG=1 cargo test
NANO_H264_REQUIRE_FFMPEG=1 cargo test --features cuda

# Check rustdoc warnings and MSRV lints:
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
cargo clippy --all-targets --no-deps -- -D warnings -D clippy::incompatible-msrv

# Run the parity check and multi-stream / single-stream benchmark harness:
cargo run --release --features cuda --example bench_and_verify -- --ticks 300
cargo run --release --features cuda --example bench_and_verify -- --custom 1920x1080 --fps 30 --bitrate 4000000
```

## About Mecha

Mecha Corporation designs autonomous intelligent robots in San Francisco,
California. Our company's mission is the proliferation of useful intelligent
machines across the world.
[Follow us on X (formerly Twitter): @mecha_corp.](https://x.com/mecha_corp)

## License and Patent Notice

Licensed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0) (see `LICENSE`).

**Patent notice:** This license covers the `nano-h264` source code and its
contributors' patent grants under Apache-2.0; it does not grant licenses to
third-party patents that may apply to the ITU-T H.264 / ISO/IEC 14496-10
standard. Users and commercial redistributors are responsible for determining
whether any third-party patent licenses are required in their jurisdiction.
