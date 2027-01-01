//! Parity verification and multi-camera / single-stream benchmark harness for `nano-h264`.
//!
//! Exercises:
//! 1. Multi-resolution Constrained Baseline (`avc1.42E0..`) bitstream generation
//!    (`1280x720`, `640x480`, non-macroblock-aligned `212x120`, and `QP=6` `I_PCM`).
//! 2. When compiled with `--features cuda`, verifies lowest-priority non-blocking
//!    CUDA stream allocation and bit-for-bit Annex-B parity (`0` byte diff)
//!    between `EncoderBackend::Simd` (NEON/SSE2/CPU) and `EncoderBackend::Cuda`.
//! 3. Measures wall-clock and process CPU (`getrusage`) cost across a 7-stream
//!    multi-camera workload (`1x 1280x720` + `3x 640x480` + `3x 212x120`
//!    @ 15 fps = `105` encoded fps) or a user-specified `--custom WxH` stream.

use nano_h264::{
    EncodeRequest, Encoder, EncoderBackend, EncoderConfig, I420Planes, MotionPrior, RateControlMode,
};
use std::{env, fs, path::Path, time::Instant};

#[cfg(all(
    target_pointer_width = "64",
    any(
        target_os = "linux",
        target_vendor = "apple",
        target_os = "freebsd",
        target_os = "openbsd"
    )
))]
fn process_cpu_seconds() -> f64 {
    #[cfg(target_vendor = "apple")]
    #[repr(C)]
    #[derive(Default)]
    struct Timeval {
        tv_sec: i64,
        tv_usec: i32,
        _pad: i32,
    }

    #[cfg(not(target_vendor = "apple"))]
    #[repr(C)]
    #[derive(Default)]
    struct Timeval {
        tv_sec: i64,
        tv_usec: i64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct RUsage {
        ru_utime: Timeval,
        ru_stime: Timeval,
        _pad: [i64; 18],
    }
    extern "C" {
        fn getrusage(who: i32, usage: *mut RUsage) -> i32;
    }
    let mut usage = RUsage::default();
    // RUSAGE_SELF == 0 on Linux, macOS, FreeBSD, and OpenBSD.
    let rc = unsafe { getrusage(0, &mut usage) };
    assert_eq!(rc, 0, "getrusage(RUSAGE_SELF) failed");
    let user = usage.ru_utime.tv_sec as f64 + usage.ru_utime.tv_usec as f64 * 1e-6;
    let sys = usage.ru_stime.tv_sec as f64 + usage.ru_stime.tv_usec as f64 * 1e-6;
    user + sys
}

#[cfg(not(all(
    target_pointer_width = "64",
    any(
        target_os = "linux",
        target_vendor = "apple",
        target_os = "freebsd",
        target_os = "openbsd"
    )
)))]
fn process_cpu_seconds() -> f64 {
    0.0
}

struct SyntheticFrame {
    width: u32,
    height: u32,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

impl SyntheticFrame {
    fn generate(
        width: u32,
        height: u32,
        pan_x: i32,
        pan_y: i32,
        moving_box: Option<(usize, usize)>,
        monochrome: bool,
    ) -> Self {
        let w = width as usize;
        let h = height as usize;
        let cw = w / 2;
        let ch = h / 2;
        let mut y = vec![16u8; w * h];
        let mut u = vec![128u8; cw * ch];
        let mut v = vec![128u8; cw * ch];

        for r in 0..h {
            for c in 0..w {
                let wx = (c as i32 + pan_x).rem_euclid(1024) as u32;
                let wy = (r as i32 + pan_y).rem_euclid(1024) as u32;
                let tile = if ((wx / 32) + (wy / 32)) & 1 == 0 {
                    52u32
                } else {
                    168u32
                };
                let grad = ((wx * 3 + wy * 5) >> 4) & 31;
                y[r * w + c] = (16 + tile + grad) as u8;
            }
        }
        if !monochrome {
            for r in 0..ch {
                for c in 0..cw {
                    let wx = (c as i32 + pan_x / 2).rem_euclid(512) as u32;
                    let wy = (r as i32 + pan_y / 2).rem_euclid(512) as u32;
                    u[r * cw + c] = (72 + ((wx * 3 + wy * 5) % 112)) as u8;
                    v[r * cw + c] = (72 + (((wx * 7) ^ (wy * 3)) % 112)) as u8;
                }
            }
        }
        if let Some((bx, by)) = moving_box {
            let bw = (w / 10).clamp(16, 64);
            let bh = (h / 8).clamp(16, 64);
            for r in by..(by + bh).min(h) {
                for c in bx..(bx + bw).min(w) {
                    y[r * w + c] = 228;
                    if !monochrome {
                        u[(r / 2) * cw + (c / 2)] = 92;
                        v[(r / 2) * cw + (c / 2)] = 212;
                    }
                }
            }
        }
        Self {
            width,
            height,
            y,
            u,
            v,
        }
    }

    fn planes(&self) -> I420Planes<'_> {
        I420Planes::contiguous(self.width, self.height, &self.y, &self.u, &self.v)
    }
}

fn encode_parity_sequence(backend: EncoderBackend, width: u32, height: u32, qp: u8) -> Vec<u8> {
    let mut enc = Encoder::new(
        EncoderConfig::new()
            .with_backend(backend)
            .with_slice_rows(3)
            .with_constant_qp(qp)
            .with_keyframe_interval(6),
    )
    .expect("create parity encoder");

    let steps = [
        (0, 0, Some((32usize, 24usize)), false, None),
        (0, 0, Some((32, 24)), false, None),
        (8, -4, Some((56, 32)), false, Some((8i16, -4i16))),
        (15, -7, Some((80, 40)), false, Some((7, -3))),
        (15, -7, None, true, None),
        (20, -4, Some((40, 28)), false, Some((5, 3))),
    ];

    let mut stream = Vec::new();
    let mut saw_ipcm = false;
    for (idx, &(px, py, mbox, force_kf, prior)) in steps.iter().enumerate() {
        let mut frame = SyntheticFrame::generate(width, height, 128 + px, 128 + py, mbox, false);
        if qp == 6 {
            let w = width as usize;
            let h = height as usize;
            for r in 0..h {
                for c in 0..w {
                    if ((r / 16) & 1) == 0 && (c / 16) == 0 {
                        frame.y[r * w + c] = 0;
                    } else if ((r / 16) & 1) == 0 && (c / 16) == 1 {
                        frame.y[r * w + c] = 255;
                    } else {
                        frame.y[r * w + c] = 192 + (((r * 7 + c * 11 + idx * 13) & 31) as u8);
                    }
                }
            }
        }
        let au = enc
            .encode(
                EncodeRequest::new(frame.planes())
                    .with_force_keyframe(force_kf)
                    .with_motion_prior(MotionPrior::from_optional_pixels(prior)),
            )
            .expect("encode parity frame");
        saw_ipcm |= au.stats.ipcm_mbs > 0;
        stream.extend_from_slice(au.annex_b);
    }
    if qp == 6 {
        assert!(saw_ipcm, "expected QP=6 parity sequence to exercise I_PCM");
    }

    if backend == EncoderBackend::Cuda && width == 1280 {
        let prio = enc
            .cuda_stream_priority()
            .expect("active CUDA stream priority");
        println!("  [cuda] verified non-blocking stream priority = {prio} (least_priority)");
    }

    stream
}

fn verify_parity_and_dump(dump_dir: Option<&Path>, backend_sel: BackendSelection) {
    println!("=== 1. Conformance & Backend Bit-Exact Parity ===");
    let run_cuda = EncoderBackend::cuda_compiled() && backend_sel != BackendSelection::Simd;
    for &(w, h, qp, label) in &[
        (1280u32, 720u32, 28u8, "720p_pano"),
        (640, 480, 28, "480p_color"),
        (212, 120, 34, "212x120_cropped"),
        (64, 48, 6, "64x48_ipcm"),
    ] {
        let simd_bytes = encode_parity_sequence(EncoderBackend::Simd, w, h, qp);
        println!(
            "  [simd] {label} ({w}x{h}@QP{qp}, 6 frames): {} bytes",
            simd_bytes.len()
        );
        if let Some(dir) = dump_dir {
            fs::create_dir_all(dir).expect("create dump dir");
            fs::write(dir.join(format!("{label}_simd.h264")), &simd_bytes)
                .expect("write simd h264");
        }

        if run_cuda {
            let cuda_bytes = encode_parity_sequence(EncoderBackend::Cuda, w, h, qp);
            assert_eq!(
                simd_bytes, cuda_bytes,
                "parity mismatch between Simd and Cuda on {label} ({w}x{h}@QP{qp})"
            );
            println!(
                "  [cuda] {label} ({w}x{h}@QP{qp}, 6 frames): bit-identical to Simd ({} bytes)",
                cuda_bytes.len()
            );
            if let Some(dir) = dump_dir {
                fs::write(dir.join(format!("{label}_cuda.h264")), &cuda_bytes)
                    .expect("write cuda h264");
            }
        }
    }
}

#[derive(Clone, Copy)]
struct StreamSpec {
    use_pan_prior: bool,
    width: u32,
    height: u32,
    rate: RateControlMode,
    monochrome: bool,
}

const MULTI_CAMERA_7_STREAMS: [StreamSpec; 7] = [
    StreamSpec {
        use_pan_prior: true,
        width: 1280,
        height: 720,
        rate: RateControlMode::bitrate(1_500_000, 28, 18, 42),
        monochrome: false,
    },
    StreamSpec {
        use_pan_prior: false,
        width: 640,
        height: 480,
        rate: RateControlMode::bitrate(1_500_000, 28, 18, 42),
        monochrome: false,
    },
    StreamSpec {
        use_pan_prior: false,
        width: 640,
        height: 480,
        rate: RateControlMode::bitrate(1_500_000, 28, 18, 42),
        monochrome: false,
    },
    StreamSpec {
        use_pan_prior: false,
        width: 640,
        height: 480,
        rate: RateControlMode::bitrate(1_500_000, 28, 18, 42),
        monochrome: false,
    },
    StreamSpec {
        use_pan_prior: false,
        width: 212,
        height: 120,
        rate: RateControlMode::bitrate(500_000, 28, 18, 42),
        monochrome: true,
    },
    StreamSpec {
        use_pan_prior: false,
        width: 212,
        height: 120,
        rate: RateControlMode::bitrate(500_000, 28, 18, 42),
        monochrome: true,
    },
    StreamSpec {
        use_pan_prior: false,
        width: 212,
        height: 120,
        rate: RateControlMode::bitrate(500_000, 28, 18, 42),
        monochrome: true,
    },
];

fn run_stream_suite_benchmark(
    specs: &[StreamSpec],
    fps: u32,
    backend: EncoderBackend,
    panning: bool,
    ticks: usize,
) {
    // Pre-generate cyclic ring of frames outside timed region so benchmark measures
    // pure encoder wall-clock and CPU cost (not synthetic texture generation).
    const PAN_X_RING: [i32; 16] = [0, 4, 8, 12, 16, 20, 24, 28, 32, 28, 24, 20, 16, 12, 8, 4];
    const BOX_X_RING: [usize; 16] = [
        24, 32, 40, 48, 56, 64, 72, 80, 88, 80, 72, 64, 56, 48, 40, 32,
    ];
    let ring_len = PAN_X_RING.len();
    let frame_rings: Vec<Vec<SyntheticFrame>> = specs
        .iter()
        .enumerate()
        .map(|(s_idx, spec)| {
            (0..ring_len)
                .map(|t| {
                    let (pan_x, pan_y, mbox) = if panning {
                        (
                            PAN_X_RING[t],
                            0,
                            Some((
                                BOX_X_RING[t] % (spec.width as usize / 2).max(16),
                                20 + (s_idx * 7) % (spec.height as usize / 3).max(16),
                            )),
                        )
                    } else if s_idx == 1 || (specs.len() == 1 && s_idx == 0) {
                        (
                            0,
                            0,
                            Some((
                                BOX_X_RING[t] % (spec.width as usize / 2).max(16),
                                40.min((spec.height as usize).saturating_sub(16)),
                            )),
                        )
                    } else {
                        (0, 0, None)
                    };
                    SyntheticFrame::generate(
                        spec.width,
                        spec.height,
                        200 + pan_x,
                        200 + pan_y,
                        mbox,
                        spec.monochrome,
                    )
                })
                .collect()
        })
        .collect();

    let mut encoders: Vec<Encoder> = specs
        .iter()
        .enumerate()
        .map(|(idx, spec)| {
            Encoder::new(
                EncoderConfig::new()
                    .with_backend(backend)
                    .with_rate_control(spec.rate)
                    .with_fps(fps)
                    .with_keyframe_interval((fps * 2).clamp(1, 3_600) as u16)
                    .with_keyframe_phase_offset((idx * 4) as u16),
            )
            .expect("init benchmark encoder")
        })
        .collect();

    for &warm in &[14usize, 15usize] {
        for (enc, ring) in encoders.iter_mut().zip(&frame_rings) {
            let _ = enc
                .encode(EncodeRequest::new(ring[warm].planes()).with_force_keyframe(warm == 14))
                .expect("warmup encode");
        }
    }

    let mut total_bytes = 0usize;
    let mut total_skip_mbs = 0u64;
    let mut total_mbs = 0u64;

    let cpu_start = process_cpu_seconds();
    let wall_start = Instant::now();

    for tick in 0..ticks {
        let prev_idx = (tick + ring_len - 1) % ring_len;
        let ring_idx = tick % ring_len;
        let dx = (PAN_X_RING[ring_idx] - PAN_X_RING[prev_idx]) as i16;
        let prior = if panning {
            MotionPrior::from_pixels(dx, 0)
        } else {
            MotionPrior::NONE
        };
        for ((enc, ring), spec) in encoders.iter_mut().zip(&frame_rings).zip(specs) {
            let au = enc
                .encode(
                    EncodeRequest::new(ring[ring_idx].planes()).with_motion_prior(
                        if spec.use_pan_prior {
                            prior
                        } else {
                            MotionPrior::NONE
                        },
                    ),
                )
                .expect("bench encode");
            total_bytes += au.annex_b.len();
            total_skip_mbs += u64::from(au.stats.p_skip_mbs);
            total_mbs += u64::from(au.stats.total_mbs());
        }
    }

    let wall_s = wall_start.elapsed().as_secs_f64();
    let cpu_s = (process_cpu_seconds() - cpu_start).max(0.0);
    let sim_duration_s = (ticks as f64) / f64::from(fps);
    let wall_ms_per_tick = (wall_s * 1_000.0) / (ticks as f64);
    let cpu_ms_per_tick = (cpu_s * 1_000.0) / (ticks as f64);
    let single_core_pct = (cpu_s / sim_duration_s) * 100.0;
    let total_kbps = ((total_bytes as f64) * 8.0) / (sim_duration_s * 1_000.0);
    let skip_pct = if total_mbs > 0 {
        (total_skip_mbs as f64 / total_mbs as f64) * 100.0
    } else {
        0.0
    };
    let mode_label = if panning {
        "panning+motion"
    } else {
        "stationary+fg "
    };

    println!(
        "  [{backend:?} | {mode_label}] {} stream(s) @ {fps}fps ({ticks} ticks = {sim_duration_s:.1}s): \
         wall={wall_ms_per_tick:.2} ms/tick | cpu={cpu_ms_per_tick:.2} ms/tick | \
         1-core={single_core_pct:.2}% | bitrate={total_kbps:.0} kbps | P_SKIP={skip_pct:.1}%",
        specs.len()
    );
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BackendSelection {
    All,
    Simd,
    Cuda,
}

fn parse_dimensions(raw: &str) -> (u32, u32) {
    let (w, h) = raw
        .split_once('x')
        .or_else(|| raw.split_once('X'))
        .expect("--custom expects <WIDTH>x<HEIGHT> (e.g. 1280x720)");
    (
        w.parse().expect("invalid width in --custom"),
        h.parse().expect("invalid height in --custom"),
    )
}

fn main() {
    let mut args = env::args().skip(1);
    let mut dump_dir = None;
    let mut ticks = 150usize;
    let mut backend_sel = BackendSelection::All;
    let mut custom_dims: Option<(u32, u32)> = None;
    let mut custom_fps = 15u32;
    let mut custom_qp: Option<u8> = None;
    let mut custom_bitrate = 1_500_000u32;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: bench_and_verify [--dump-h264 <dir>] [--ticks <N>=150] \
                     [--backend all|simd|cuda] [--custom <WxH>] [--fps <F>=15] \
                     [--qp <Q>] [--bitrate <BPS>=1500000]"
                );
                return;
            }
            "--dump-h264" => {
                dump_dir = Some(
                    args.next()
                        .expect("--dump-h264 requires an output directory"),
                );
            }
            "--ticks" => {
                ticks = args
                    .next()
                    .expect("--ticks requires an integer >= 1")
                    .parse()
                    .expect("invalid --ticks integer");
                assert!(ticks >= 1, "--ticks must be >= 1");
            }
            "--backend" => {
                backend_sel = match args
                    .next()
                    .expect("--backend requires all|simd|cuda")
                    .as_str()
                {
                    "all" => BackendSelection::All,
                    "simd" => BackendSelection::Simd,
                    "cuda" => {
                        assert!(
                            EncoderBackend::cuda_compiled(),
                            "--backend cuda requested, but `bench_and_verify` was built without `--features cuda`"
                        );
                        BackendSelection::Cuda
                    }
                    other => panic!("invalid --backend `{other}` (expected all|simd|cuda)"),
                };
            }
            "--custom" => {
                custom_dims = Some(parse_dimensions(
                    &args.next().expect("--custom requires <WIDTH>x<HEIGHT>"),
                ));
            }
            "--fps" => {
                custom_fps = args
                    .next()
                    .expect("--fps requires an integer 1..=120")
                    .parse()
                    .expect("invalid --fps integer");
            }
            "--qp" => {
                custom_qp = Some(
                    args.next()
                        .expect("--qp requires an integer 6..=50")
                        .parse()
                        .expect("invalid --qp integer"),
                );
            }
            "--bitrate" => {
                custom_bitrate = args
                    .next()
                    .expect("--bitrate requires bits/sec")
                    .parse()
                    .expect("invalid --bitrate integer");
            }
            other => {
                panic!(
                    "unknown argument `{other}` (supported: --dump-h264 <dir>, --ticks <N>, \
                     --backend all|simd|cuda, --custom <WxH>, --fps <F>, --qp <Q>, --bitrate <BPS>)"
                )
            }
        }
    }

    verify_parity_and_dump(dump_dir.as_deref().map(Path::new), backend_sel);

    let backends: &[EncoderBackend] = match backend_sel {
        BackendSelection::Simd => &[EncoderBackend::Simd],
        BackendSelection::Cuda => &[EncoderBackend::Cuda],
        BackendSelection::All if EncoderBackend::cuda_compiled() => {
            &[EncoderBackend::Simd, EncoderBackend::Cuda]
        }
        BackendSelection::All => &[EncoderBackend::Simd],
    };

    if let Some((width, height)) = custom_dims {
        let rate = match custom_qp {
            Some(qp) => RateControlMode::constant_qp(qp),
            None => RateControlMode::bitrate(custom_bitrate, 28, 18, 42),
        };
        let custom_spec = [StreamSpec {
            use_pan_prior: true,
            width,
            height,
            rate,
            monochrome: false,
        }];
        println!("\n=== 2. Custom Single-Stream Workload ({width}x{height} @ {custom_fps}fps) ===");
        for &backend in backends {
            run_stream_suite_benchmark(&custom_spec, custom_fps, backend, false, ticks);
            run_stream_suite_benchmark(&custom_spec, custom_fps, backend, true, ticks);
        }
    } else {
        println!(
            "\n=== 2. Multi-Camera 7-Stream Workload (1x720p + 3x480p + 3x212x120 @ 15fps = 105 fps) ==="
        );
        for &backend in backends {
            run_stream_suite_benchmark(&MULTI_CAMERA_7_STREAMS, 15, backend, false, ticks);
            run_stream_suite_benchmark(&MULTI_CAMERA_7_STREAMS, 15, backend, true, ticks);
        }
    }
}
