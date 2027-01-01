use super::*;
use std::process::{Command, Stdio};

fn make_textured_frame(
    width: usize,
    height: usize,
    pan_x: i32,
    pan_y: i32,
    moving_box: Option<(usize, usize)>,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut y = vec![0u8; width * height];
    let cw = width / 2;
    let ch = height / 2;
    let mut u = vec![128u8; cw * ch];
    let mut v = vec![128u8; cw * ch];

    for r in 0..height {
        for c in 0..width {
            let wx = (c as i32 + pan_x).rem_euclid(512) as u32;
            let wy = (r as i32 + pan_y).rem_euclid(512) as u32;
            let hash = wx
                .wrapping_mul(37)
                .wrapping_add(wy.wrapping_mul(91))
                .wrapping_add((wx ^ wy).wrapping_mul(13));
            let checker = if ((wx / 24) + (wy / 24)) & 1 == 0 {
                45u32
            } else {
                185u32
            };
            y[r * width + c] = (16 + ((checker + (hash & 31)) % 210)) as u8;
        }
    }
    for r in 0..ch {
        for c in 0..cw {
            let wx = (c as i32 + pan_x / 2).rem_euclid(256) as u32;
            let wy = (r as i32 + pan_y / 2).rem_euclid(256) as u32;
            u[r * cw + c] = (64 + ((wx.wrapping_mul(5) + wy.wrapping_mul(3)) % 128)) as u8;
            v[r * cw + c] = (64 + ((wx.wrapping_mul(7) ^ wy.wrapping_mul(11)) % 128)) as u8;
        }
    }
    if let Some((bx, by)) = moving_box {
        for r in by..(by + 28).min(height) {
            for c in bx..(bx + 28).min(width) {
                y[r * width + c] = 230;
                u[(r / 2) * cw + (c / 2)] = 90;
                v[(r / 2) * cw + (c / 2)] = 220;
            }
        }
    }
    (y, u, v)
}

fn find_ffmpeg() -> Option<&'static str> {
    static FFMPEG_BIN: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    FFMPEG_BIN
        .get_or_init(|| {
            let works = |bin: &str| {
                Command::new(bin)
                    .arg("-version")
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .is_ok_and(|s| s.success())
            };
            if let Ok(explicit) = std::env::var("FFMPEG") {
                if !explicit.is_empty() && works(&explicit) {
                    return Some(explicit);
                }
            }
            if works("ffmpeg") {
                return Some("ffmpeg".into());
            }
            let mut candidates: Vec<String> = std::fs::read_dir("/nix/store")
                .ok()?
                .flatten()
                .filter_map(|entry| {
                    let name = entry.file_name();
                    let s = name.to_string_lossy();
                    if s.contains("ffmpeg-") && s.ends_with("-bin") {
                        let bin = entry.path().join("bin/ffmpeg");
                        if bin.is_file() {
                            return Some(bin.to_string_lossy().into_owned());
                        }
                    }
                    None
                })
                .collect();
            candidates.sort();
            candidates.into_iter().rev().find(|bin| works(bin))
        })
        .as_deref()
}

fn require_or_find_ffmpeg() -> Option<&'static str> {
    let found = find_ffmpeg();
    let required = std::env::var("NANO_H264_REQUIRE_FFMPEG")
        .is_ok_and(|v| !v.trim().is_empty() && v.trim() != "0");
    assert!(
        !required || found.is_some(),
        "NANO_H264_REQUIRE_FFMPEG is set, but no working `ffmpeg` binary was found via FFMPEG or PATH"
    );
    found
}

fn decode_with_ffmpeg(ffmpeg: &str, annex_b: &[u8], width: usize, height: usize) -> Vec<u8> {
    use std::io::Write;
    let mut child = Command::new(ffmpeg)
        .args([
            "-v", "error", "-f", "h264", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "yuv420p",
            "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn ffmpeg");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(annex_b)
        .expect("write h264 to ffmpeg stdin");
    let output = child.wait_with_output().expect("wait ffmpeg");
    assert!(
        output.status.success() && output.stderr.is_empty(),
        "ffmpeg H.264 decode failed (status={:?}, width={width}, height={height}): {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

#[test]
fn config_and_plane_validation_reject_illegal_inputs() {
    assert!(Encoder::new(EncoderConfig::new().with_slice_rows(0)).is_err());
    assert!(Encoder::new(EncoderConfig::new().with_qp_bounds(28, 35, 25)).is_err());
    assert!(Encoder::new(EncoderConfig::new().with_constant_qp(55)).is_err());
    assert!(
        Encoder::new(EncoderConfig::new().with_target_bitrate_bps(MAX_TARGET_BITRATE_BPS + 1))
            .is_err()
    );

    let mut enc = Encoder::new(EncoderConfig::default()).unwrap();
    let bad = I420Planes::contiguous(9, 10, &[0; 100], &[0; 25], &[0; 25]);
    assert!(enc.encode(EncodeRequest::new(bad)).is_err());

    // Stride arithmetic overflow returns `Err(InvalidFrame)` rather than wrapping `usize`.
    let overflow_stride = I420Planes::strided(
        16,
        16,
        &[0; 256],
        (usize::MAX / 15) + 1,
        &[0; 64],
        8,
        &[0; 64],
        8,
    );
    assert!(matches!(
        enc.encode(EncodeRequest::new(overflow_stride)),
        Err(Error::InvalidFrame(_))
    ));

    // Configurations exceeding ITU-T H.264 Level 5.2 (MaxFS = 36,864 MBs, MaxMBPS = 2,073,600 MBs/s,
    // Baseline MaxBR = 240 Mbps) are rejected before allocating session buffers or emitting SPS.
    assert_eq!(
        bitstream::select_level(80, 45, 30, 2_000_000),
        Some(H264Level::L3_1)
    ); // 1280x720@30, 2 Mbps -> Level 3.1
    assert_eq!(
        bitstream::select_level(120, 68, 30, 4_000_000),
        Some(H264Level::L4_0)
    ); // 1920x1080@30, 4 Mbps -> Level 4.0
    assert_eq!(
        bitstream::select_level(120, 68, 30, 30_000_000),
        Some(H264Level::L4_1)
    ); // 1920x1080@30, 30 Mbps (>20 Mbps Level 4.0 MaxBR) -> Level 4.1
    assert_eq!(
        bitstream::select_level(240, 135, 30, 40_000_000),
        Some(H264Level::L5_1)
    ); // 3840x2160@30 -> Level 5.1
    assert_eq!(
        bitstream::select_level(240, 135, 60, 80_000_000),
        Some(H264Level::L5_2)
    ); // 3840x2160@60 -> Level 5.2
    assert_eq!(bitstream::select_level(256, 256, 15, 0), None); // 4096x4096 -> 65,536 MBs > 36,864
    assert_eq!(bitstream::select_level(240, 135, 120, 0), None); // 3840x2160@120 -> 3.888M MB/s > 2.0736M

    let y_4k_sq = vec![16u8; 4096 * 4096];
    let uv_4k_sq = vec![128u8; 2048 * 2048];
    let err_4k_sq = enc.encode(EncodeRequest::new(I420Planes::contiguous(
        4096, 4096, &y_4k_sq, &uv_4k_sq, &uv_4k_sq,
    )));
    assert!(matches!(err_4k_sq, Err(Error::InvalidFrame(_))));

    // Wide horizontal motion priors (`+260 px` = `+1040` qpel, exceeding `2^10 - 1`)
    // round-trip through FFmpeg under VUI `log2_max_mv_length_horizontal = 11`.
    if let Some(ffmpeg) = require_or_find_ffmpeg() {
        let (w, h) = (1280usize, 320usize);
        let mut wide_enc =
            Encoder::new(EncoderConfig::new().with_slice_rows(4).with_constant_qp(26)).unwrap();
        let (y0, u0, v0) = make_textured_frame(w, h, 0, 0, None);
        let (y1, u1, v1) = make_textured_frame(w, h, 260, 0, None);
        let mut stream = Vec::new();
        let au0 = wide_enc
            .encode(EncodeRequest::new(I420Planes::contiguous(
                w as u32, h as u32, &y0, &u0, &v0,
            )))
            .unwrap();
        stream.extend_from_slice(au0.annex_b);
        let exp0 = wide_enc.copy_current_reference_cropped().unwrap();

        let au1 = wide_enc
            .encode(
                EncodeRequest::new(I420Planes::contiguous(w as u32, h as u32, &y1, &u1, &v1))
                    .with_motion_prior(MotionPrior::from_pixels(256, 0)),
            )
            .unwrap();
        assert_eq!(au1.global_mv_px, (260, 0));
        stream.extend_from_slice(au1.annex_b);
        let exp1 = wide_enc.copy_current_reference_cropped().unwrap();

        let decoded = decode_with_ffmpeg(ffmpeg, &stream, w, h);
        let frame_bytes = w * h + (w / 2) * (h / 2) * 2;
        assert_eq!(decoded.len(), 2 * frame_bytes);
        for (idx, (ey, eu, ev)) in [exp0, exp1].iter().enumerate() {
            let base = idx * frame_bytes;
            let ly = w * h;
            let lc = (w / 2) * (h / 2);
            assert_eq!(&decoded[base..base + ly], ey.as_slice());
            assert_eq!(&decoded[base + ly..base + ly + lc], eu.as_slice());
            assert_eq!(&decoded[base + ly + lc..base + ly + 2 * lc], ev.as_slice());
        }
    }
}

#[test]
fn static_and_panning_scenes_collapse_interior_mbs_into_p_skip() {
    let (w, h) = (320usize, 192usize); // 20 x 12 = 240 MBs, 4 slices of 3 rows
    let mut enc = Encoder::new(
        EncoderConfig::new()
            .with_slice_rows(3)
            .with_qp_bounds(20, 18, 42),
    )
    .unwrap();

    let (y0, u0, v0) = make_textured_frame(w, h, 40, 20, None);
    let planes0 = I420Planes::contiguous(w as u32, h as u32, &y0, &u0, &v0);
    let idr_len = {
        let au0 = enc.encode(EncodeRequest::new(planes0)).unwrap();
        assert!(au0.is_keyframe);
        assert_eq!(au0.stats.intra_mbs, 240);
        au0.annex_b.len()
    };

    // Frame 1 settles IDR quantization residuals; frame 2 collapses all 240 MBs
    // across 4 slices into < 80 bytes of P_SKIP.
    let _ = enc.encode(EncodeRequest::new(planes0)).unwrap();
    let au_static = enc.encode(EncodeRequest::new(planes0)).unwrap();
    assert!(!au_static.is_keyframe);
    assert_eq!(au_static.global_mv_px, (0, 0));
    assert_eq!(au_static.stats.p_skip_mbs, 240);
    assert!(
        au_static.annex_b.len() < 80,
        "240 skipped MBs across 4 slices should take < 80 bytes (got {})",
        au_static.annex_b.len()
    );
    assert!(idr_len > au_static.annex_b.len() * 20);

    // Camera pan by (+8, +4) px (`cur(x, y) == prev(x + 8, y + 4)`): interior MBs
    // inherit `mv_skip == (32, 16)` from slice-border `P_L0_16x16` blocks.
    let (y2, u2, v2) = make_textured_frame(w, h, 48, 24, None);
    let au_pan = enc
        .encode(
            EncodeRequest::new(I420Planes::contiguous(w as u32, h as u32, &y2, &u2, &v2))
                .with_motion_prior(MotionPrior::from_pixels(8, 4)),
        )
        .unwrap();
    assert_eq!(au_pan.global_mv_px, (8, 4));
    assert!(
        au_pan.stats.p_skip_mbs >= 100,
        "expected neighbor-seeded P_SKIP on interior panning MBs, got {:?}",
        au_pan.stats
    );

    // Fast pan (+60 px horizontal shift, exceeding `search_range_px = 24`) seeded
    // with `MotionPrior(62, 0)` refines to `(60, 0)` and preserves interior `P_SKIP`.
    let (y3, u3, v3) = make_textured_frame(w, h, 108, 24, None);
    let au_fast_spin = enc
        .encode(
            EncodeRequest::new(I420Planes::contiguous(w as u32, h as u32, &y3, &u3, &v3))
                .with_motion_prior(MotionPrior::from_pixels(62, 0)),
        )
        .unwrap();
    assert_eq!(au_fast_spin.global_mv_px, (60, 0));
    assert!(
        au_fast_spin.stats.p_skip_mbs >= 100,
        "expected fast-pan motion prior to lock onto +60 px and preserve P_SKIP, got {:?}",
        au_fast_spin.stats
    );
}

#[test]
fn multi_slice_idr_p_skip_pan_cropped_and_high_qp_are_bit_exact_with_ffmpeg() {
    let Some(ffmpeg) = require_or_find_ffmpeg() else {
        eprintln!("ffmpeg not found via FFMPEG or PATH; skipping external decoder parity check");
        return;
    };

    // Exercise macroblock-aligned 320x192, cropped 212x120, QP=34 (Table 8-15
    // chroma qP_C != luma QP), and QP=18.
    for &(w, h, qp) in &[(320usize, 192usize, 26u8), (212, 120, 34), (160, 120, 18)] {
        let mut enc = Encoder::new(
            EncoderConfig::new()
                .with_slice_rows(2)
                .with_constant_qp(qp)
                .with_keyframe_interval(5),
        )
        .unwrap();

        let mut full_stream = Vec::new();
        let mut expected_frames: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = Vec::new();

        let motions = [
            (0, 0, Some((24usize, 20usize)), false), // 0: IDR
            (0, 0, Some((24, 20)), false),           // 1: P_SKIP static
            (6, -4, Some((44, 32)), false),          // 2: P_SKIP + P_16x16 pan + moving object
            (12, -6, Some((64, 40)), false), // 3: odd-pixel pan (eighth-pel 4/8 chroma bilinear)
            (12, -6, None, true),            // 4: forced mid-stream IDR
            (16, -2, Some((30, 50)), false), // 5: post-IDR P-frame
        ];

        for &(px, py, mbox, force_kf) in &motions {
            let (y, u, v) = make_textured_frame(w, h, 64 + px, 64 + py, mbox);
            let au = enc
                .encode(
                    EncodeRequest::new(I420Planes::contiguous(w as u32, h as u32, &y, &u, &v))
                        .with_force_keyframe(force_kf),
                )
                .unwrap();
            full_stream.extend_from_slice(au.annex_b);
            expected_frames.push(enc.copy_current_reference_cropped().unwrap());
        }

        let decoded = decode_with_ffmpeg(ffmpeg, &full_stream, w, h);
        let frame_bytes = w * h + (w / 2) * (h / 2) * 2;
        assert_eq!(
            decoded.len(),
            expected_frames.len() * frame_bytes,
            "ffmpeg decoded unexpected frame count for {w}x{h}@QP{qp}"
        );

        // Verify exact sample parity between closed-loop reference planes and FFmpeg's decoder.
        let ly = w * h;
        let lc = (w / 2) * (h / 2);
        for (f_idx, (exp_y, exp_u, exp_v)) in expected_frames.iter().enumerate() {
            let base = f_idx * frame_bytes;
            let dec_y = &decoded[base..base + ly];
            let dec_u = &decoded[base + ly..base + ly + lc];
            let dec_v = &decoded[base + ly + lc..base + ly + 2 * lc];
            assert_eq!(
                dec_y,
                exp_y.as_slice(),
                "Y plane drift at frame {f_idx} ({w}x{h}@QP{qp})"
            );
            assert_eq!(
                dec_u,
                exp_u.as_slice(),
                "U plane drift at frame {f_idx} ({w}x{h}@QP{qp})"
            );
            assert_eq!(
                dec_v,
                exp_v.as_slice(),
                "V plane drift at frame {f_idx} ({w}x{h}@QP{qp})"
            );
        }
    }
}

#[test]
fn ipcm_escape_hatch_round_trips_extreme_low_qp_steps_through_ffmpeg() {
    let (w, h) = (64usize, 32usize); // 4 x 2 = 8 MBs
    let mut enc =
        Encoder::new(EncoderConfig::new().with_slice_rows(2).with_constant_qp(6)).unwrap();

    // Frame 0 (IDR): MB (0, 0) = 0, MB (1, 0) = 255 -> 0..255 step at QP=6 exceeds
    // CAVLC's 2040 level ceiling and triggers lossless I_PCM (`mb_type = 25`).
    let mut y0 = vec![0u8; w * h];
    for r in 0..16 {
        y0[r * w + 16..r * w + 32].fill(255);
    }
    let u0 = vec![128u8; (w / 2) * (h / 2)];
    let v0 = vec![128u8; (w / 2) * (h / 2)];

    let mut stream = Vec::new();
    let au0 = enc
        .encode(EncodeRequest::new(I420Planes::contiguous(
            w as u32, h as u32, &y0, &u0, &v0,
        )))
        .unwrap();
    assert!(
        au0.stats.ipcm_mbs >= 1,
        "expected IDR I_PCM fallback, got {:?}",
        au0.stats
    );
    stream.extend_from_slice(au0.annex_b);
    let exp0 = enc.copy_current_reference_cropped().unwrap();

    // Frame 1 (P-slice): exercise P-slice `I_PCM` (`mb_type = 30`, Table 7-13)
    // followed by coded CAVLC neighbor blocks (`TotalCoeff = 16` per §9.2.1).
    let mut y1 = y0.clone();
    for r in 0..16 {
        for c in 32..64 {
            y1[r * w + c] = ((r * 13 + c * 29) & 0xFF) as u8;
        }
    }
    let mut cur_padded = PaddedFrame::new(w, h);
    cur_padded.y.copy_from_slice(&y1);
    cur_padded.u.copy_from_slice(&u0);
    cur_padded.v.copy_from_slice(&v0);
    let SessionState::Active(sess) = &mut enc.state else {
        unreachable!();
    };
    #[allow(irrefutable_let_patterns)]
    let BackendSession::Simd(simd) = &mut sess.backend
    else {
        unreachable!();
    };
    let SimdSession {
        prev_ref, next_ref, ..
    } = &mut **simd;
    let mut inter_headers = vec![AnalyzedInterMbHeader::default(); (w / 16) * (h / 16)];
    let mut inter_coeffs = vec![AnalyzedInterMbCoeffs::default(); (w / 16) * (h / 16)];
    for mb_y in 0..(h / 16) {
        for mb_x in 0..(w / 16) {
            let idx = mb_y * (w / 16) + mb_x;
            if (mb_x, mb_y) == (2, 0) {
                inter_headers[idx].force_ipcm = 1;
                simd::copy_ipcm_to_recon_and_payload(
                    &cur_padded,
                    next_ref,
                    mb_x,
                    mb_y,
                    inter_coeffs[idx].ipcm_bytes_mut(),
                );
            } else {
                inter_headers[idx] = analyze_and_recon_inter_mb(
                    &cur_padded,
                    prev_ref,
                    next_ref,
                    mb_x,
                    mb_y,
                    (0, 0),
                    None,
                    16,
                    SkipThresholds::default(),
                    18,
                    &mut inter_coeffs[idx],
                );
            }
        }
    }
    std::mem::swap(prev_ref, next_ref);
    let mut p_annex_b = AnnexBBuffer::with_capacity(4096, 8);
    let mut bw = BitWriter::with_capacity(4096);
    let p_stats = pack_inter_slices(
        &mut p_annex_b,
        &mut bw,
        &inter_headers,
        &inter_coeffs,
        w / 16,
        h / 16,
        2,
        1,
        18,
    );
    assert_eq!(p_stats.ipcm_mbs, 1);
    assert!(p_stats.p_inter_mbs >= 1);
    stream.extend_from_slice(p_annex_b.as_bytes());
    let exp1 = enc.copy_current_reference_cropped().unwrap();

    if let Some(ffmpeg) = require_or_find_ffmpeg() {
        let decoded = decode_with_ffmpeg(ffmpeg, &stream, w, h);
        let frame_bytes = w * h + (w / 2) * (h / 2) * 2;
        assert_eq!(decoded.len(), 2 * frame_bytes);
        for (idx, (ey, eu, ev)) in [exp0, exp1].iter().enumerate() {
            let base = idx * frame_bytes;
            let ly = w * h;
            let lc = (w / 2) * (h / 2);
            assert_eq!(&decoded[base..base + ly], ey.as_slice());
            assert_eq!(&decoded[base + ly..base + ly + lc], eu.as_slice());
            assert_eq!(&decoded[base + ly + lc..base + ly + 2 * lc], ev.as_slice());
        }
    }
}

#[test]
fn reference_chain_preserves_monotonic_idr_id_and_recovers_from_invalidation() {
    let mut enc = Encoder::new(EncoderConfig::default()).unwrap();
    let (y64, u64, v64) = (
        vec![120u8; 64 * 48],
        vec![128u8; 32 * 24],
        vec![128u8; 32 * 24],
    );
    let planes64 = I420Planes::contiguous(64, 48, &y64, &u64, &v64);
    // Frame 0: initial IDR (`next_idr_pic_id` advances 0 -> 1).
    let au0 = enc.encode(EncodeRequest::new(planes64)).unwrap();
    assert!(au0.is_keyframe);

    // Failed validation in `Tracking` does not corrupt `ReferenceChain`.
    let bad = enc.encode(EncodeRequest::new(I420Planes {
        width: 63,
        ..planes64
    }));
    assert!(matches!(bad, Err(Error::InvalidFrame(_))));

    // Frame 1: still `Tracking` -> delta P-frame (`frame_num_mod16 == 1`).
    let au1 = enc.encode(EncodeRequest::new(planes64)).unwrap();
    assert!(!au1.is_keyframe);

    // Explicit keyframe invalidation transitions `Tracking -> NeedsIdr { next_idr_pic_id: 1 }`.
    enc.request_keyframe();
    let au2 = enc.encode(EncodeRequest::new(planes64)).unwrap();
    assert!(au2.is_keyframe);

    // Mid-stream resolution change replaces `ActiveSession` atomically while preserving `next_idr_pic_id == 2`.
    let (y96, u96, v96) = (
        vec![140u8; 96 * 64],
        vec![128u8; 48 * 32],
        vec![128u8; 48 * 32],
    );
    let au3 = enc
        .encode(EncodeRequest::new(I420Planes::contiguous(
            96, 64, &y96, &u96, &v96,
        )))
        .unwrap();
    assert!(au3.is_keyframe);
    let SessionState::Active(s) = &enc.state else {
        unreachable!();
    };
    assert_eq!(
        s.chain,
        ReferenceChain::Tracking {
            frame_num_mod16: 0,
            next_idr_pic_id: 3,
            frames_since_idr: 1,
        }
    );
}

#[test]
fn nal_units_avcc_color_vui_and_motion_prior_helpers_round_trip() {
    let cfg = EncoderConfig::new()
        .with_color(ColorDescription::BT709_FULL)
        .with_slice_rows(2)
        .with_fps(30);
    assert_eq!(cfg.level_idc_for(1280, 720), Some(31));
    assert_eq!(cfg.rfc6381_codec_for(1280, 720), Some("avc1.42E01F"));
    assert_eq!(cfg.rfc6381_codec_for(1920, 1080), Some("avc1.42E028"));
    assert_eq!(
        cfg.with_target_bitrate_bps(30_000_000)
            .rfc6381_codec_for(1920, 1080),
        Some("avc1.42E029")
    );
    assert_eq!(cfg.rfc6381_codec_for(127, 720), None);
    let pre_avcc = cfg
        .avcc_description_for(64, 48)
        .expect("pre-frame avcC for 64x48");

    let mut enc = Encoder::new(cfg).unwrap();
    assert!(enc.level_idc().is_none());
    assert!(enc.rfc6381_codec().is_none());
    assert!(enc.avcc_description().is_none());

    let (y, u, v) = make_textured_frame(64, 48, 0, 0, Some((8, 8)));
    let mut packed = Vec::with_capacity(y.len() + u.len() + v.len());
    packed.extend_from_slice(&y);
    packed.extend_from_slice(&u);
    packed.extend_from_slice(&v);
    let planes = I420Planes::from_packed_i420(64, 48, &packed).unwrap();

    let idr = enc.encode(EncodeRequest::new(planes)).unwrap();
    assert!(idr.is_keyframe);
    assert_eq!(idr.rfc6381_codec(), "avc1.42E01F");
    // 48 px = 3 MB rows; at slice_rows = 2 -> 2 IDR slices + SPS + PPS = 4 NALs.
    let nals: Vec<&[u8]> = idr.nal_units().collect();
    assert_eq!(nals.len(), 4);
    assert_eq!(nals[0][0] & 0x1F, 7); // SPS
    assert_eq!(nals[1][0] & 0x1F, 8); // PPS
    assert_eq!(nals[2][0] & 0x1F, 5); // IDR slice 0
    assert_eq!(nals[3][0] & 0x1F, 5); // IDR slice 1
    assert_eq!(idr.nal_units().next_back().unwrap(), nals[3]);

    // Reconstruct Annex-B from `nal_units()` and verify byte-exact equality.
    let mut rebuilt = Vec::new();
    for nal in idr.nal_units() {
        rebuilt.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
        rebuilt.extend_from_slice(nal);
    }
    assert_eq!(rebuilt, idr.annex_b);

    // Verify ISO/IEC 14496-15 `avcC` record and length-prefixed `avc1` sample exclude SPS/PPS.
    let avcc = idr.avcc_description();
    assert_eq!(avcc, pre_avcc);
    assert_eq!(&avcc[0..6], &[0x01, 0x42, 0xE0, 31, 0xFF, 0xE1]);
    let sps_len = u16::from_be_bytes([avcc[6], avcc[7]]) as usize;
    assert_eq!(&avcc[8..8 + sps_len], idr.sps_nal());
    assert_eq!(avcc[8 + sps_len], 0x01);
    let pps_len = u16::from_be_bytes([avcc[9 + sps_len], avcc[10 + sps_len]]) as usize;
    assert_eq!(&avcc[11 + sps_len..11 + sps_len + pps_len], idr.pps_nal());

    let mut sample = Vec::new();
    idr.write_avcc_sample(&mut sample);
    let mut cursor = &sample[..];
    let mut sample_nals = Vec::new();
    while !cursor.is_empty() {
        let len = u32::from_be_bytes(cursor[0..4].try_into().unwrap()) as usize;
        sample_nals.push(&cursor[4..4 + len]);
        cursor = &cursor[4 + len..];
    }
    assert_eq!(sample_nals, &nals[2..4]);

    let idr_bytes = idr.annex_b.to_vec();
    if let Some(ffmpeg) = require_or_find_ffmpeg() {
        let decoded = decode_with_ffmpeg(ffmpeg, &idr_bytes, 64, 48);
        assert_eq!(decoded.len(), 64 * 48 * 3 / 2);
    }

    // Verify `ColorDescription::UNSPECIFIED_LIMITED` SPS VUI round-trips cleanly.
    let mut unspec_enc =
        Encoder::new(EncoderConfig::new().with_color(ColorDescription::UNSPECIFIED_LIMITED))
            .unwrap();
    let unspec_idr = unspec_enc.encode(EncodeRequest::new(planes)).unwrap();
    assert_ne!(unspec_idr.sps_nal(), idr_sps_snapshot(&idr_bytes));

    // Sensor-fusion motion priors.
    let fx_pano = 1280.0 / PI;
    assert_eq!(
        MotionPrior::from_equirectangular_yaw_delta(fx_pano, 0.15, 256).global_mv_px(),
        Some((-61, 0))
    );
    assert_eq!(
        MotionPrior::from_equirectangular_delta(fx_pano, fx_pano, 0.15, -0.05, 256).global_mv_px(),
        Some((-61, 20))
    );
    assert_eq!(
        MotionPrior::from_pinhole_angular_delta(500.0, 500.0, 0.04, -0.02, 128).global_mv_px(),
        Some((-20, 10))
    );
    // Reject divergent >= 60 deg pinhole rotations and out-of-window / out-of-VUI displacements.
    assert_eq!(
        MotionPrior::from_pinhole_angular_delta(500.0, 500.0, 1.2, 0.0, 512),
        MotionPrior::NONE
    );
    assert_eq!(
        MotionPrior::from_equirectangular_delta(fx_pano, fx_pano, 0.0, -0.5, 512),
        MotionPrior::NONE
    );
    // Clamp extreme direct pixel priors to legal VUI MV bounds (`const fn` safe).
    const CLAMPED_CONST_PRIOR: MotionPrior = MotionPrior::from_pixels(9999, -9999);
    assert_eq!(
        CLAMPED_CONST_PRIOR.global_mv_px(),
        Some((MAX_MV_X_PX, MIN_MV_Y_PX))
    );
}

fn idr_sps_snapshot(annex_b: &[u8]) -> &[u8] {
    assert_eq!(&annex_b[0..4], &[0, 0, 0, 1]);
    let rest = &annex_b[4..];
    let next = rest
        .windows(4)
        .position(|w| w == [0, 0, 0, 1])
        .unwrap_or(rest.len());
    &rest[..next]
}

#[test]
fn rate_control_fps_jitter_preserves_sps_level_and_forced_keyframes_preserve_phase_stagger() {
    // At 1280x720@30 (exact ITU-T H.264 Level 3.1 MaxMBPS = 108,000 boundary),
    // WebRTC `RateControlTarget.framerate_fps = 30.05` float jitter keeps
    // `level_idc == 31` without forcing an unplanned mid-stream IDR keyframe.
    let mut enc_720 = Encoder::new(
        EncoderConfig::new()
            .with_fps(30)
            .with_keyframes_on_demand()
            .with_target_bitrate_bps(2_000_000),
    )
    .unwrap();
    let y720 = vec![96u8; 1280 * 720];
    let uv720 = vec![128u8; 640 * 360];
    let planes720 = I420Planes::contiguous(1280, 720, &y720, &uv720, &uv720);
    let idr = enc_720.encode(EncodeRequest::new(planes720)).unwrap();
    assert!(idr.is_keyframe);
    assert_eq!(idr.level_idc(), 31);
    assert_eq!(idr.rfc6381_codec(), "avc1.42E01F");
    let initial_sps = idr.sps_nal().to_vec();

    for _ in 0..8 {
        let delta = enc_720
            .encode(
                EncodeRequest::new(planes720)
                    .with_rate_control(Some(RateControlTarget::new(18_000, 30.05))),
            )
            .unwrap();
        assert!(
            !delta.is_keyframe,
            "OnDemand schedule + 30.05 fps jitter emitted an unplanned IDR"
        );
        assert_eq!(delta.level_idc(), 31);
        assert_eq!(delta.sps_nal(), initial_sps.as_slice());
    }

    // Sub-floor WebRTC congestion targets (`12_000` bps < `MIN_TARGET_BITRATE_BPS`)
    // clamp to `32_000` bps, raising QP on high-motion frames, and a mid-stream
    // resolution change resets leaky-bucket debt back to `initial_qp`.
    let (yt0, ut0, vt0) = make_textured_frame(320, 192, 0, 0, Some((20, 20)));
    let (yt1, ut1, vt1) = make_textured_frame(320, 192, 19, -13, Some((90, 70)));
    let mut rc_enc = Encoder::new(
        EncoderConfig::new()
            .with_fps(30)
            .with_target_bitrate_bps(1_500_000)
            .with_qp_bounds(26, 18, 44),
    )
    .unwrap();
    let _ = rc_enc
        .encode(
            EncodeRequest::new(I420Planes::contiguous(320, 192, &yt0, &ut0, &vt0))
                .with_rate_control(Some(RateControlTarget::new(12_000, 30.0))),
        )
        .unwrap();
    for i in 0..4 {
        let (y, u, v) = if i % 2 == 0 {
            (&yt1, &ut1, &vt1)
        } else {
            (&yt0, &ut0, &vt0)
        };
        let _ = rc_enc
            .encode(EncodeRequest::new(I420Planes::contiguous(
                320, 192, y, u, v,
            )))
            .unwrap();
    }
    let drifted = rc_enc
        .encode(EncodeRequest::new(I420Planes::contiguous(
            320, 192, &yt1, &ut1, &vt1,
        )))
        .unwrap();
    assert!(
        drifted.qp > 26,
        "clamped low-bitrate congestion target should raise QP above 26 (got {})",
        drifted.qp
    );
    let y64 = vec![96u8; 64 * 48];
    let uv64 = vec![128u8; 32 * 24];
    let reset_au = rc_enc
        .encode(EncodeRequest::new(I420Planes::contiguous(
            64, 48, &y64, &uv64, &uv64,
        )))
        .unwrap();
    assert!(reset_au.is_keyframe);
    assert_eq!(
        reset_au.qp, 26,
        "mid-stream resolution change should reset RateController to initial_qp"
    );

    // Simultaneous `with_force_keyframe(true)` across two encoders with distinct
    // `keyframe_phase_offset`s preserves staggered periodic IDRs afterward.
    let mut track_a = Encoder::new(
        EncoderConfig::new()
            .with_keyframe_interval(6)
            .with_keyframe_phase_offset(0),
    )
    .unwrap();
    let mut track_b = Encoder::new(
        EncoderConfig::new()
            .with_keyframe_interval(6)
            .with_keyframe_phase_offset(3),
    )
    .unwrap();
    let planes64 = I420Planes::contiguous(64, 48, &y64, &uv64, &uv64);
    assert!(
        track_a
            .encode(EncodeRequest::new(planes64))
            .unwrap()
            .is_keyframe
    );
    assert!(
        track_b
            .encode(EncodeRequest::new(planes64))
            .unwrap()
            .is_keyframe
    );
    assert!(
        !track_a
            .encode(EncodeRequest::new(planes64))
            .unwrap()
            .is_keyframe
    );
    assert!(
        !track_b
            .encode(EncodeRequest::new(planes64))
            .unwrap()
            .is_keyframe
    );

    assert!(
        track_a
            .encode(EncodeRequest::new(planes64).with_force_keyframe(true))
            .unwrap()
            .is_keyframe
    );
    assert!(
        track_b
            .encode(EncodeRequest::new(planes64).with_force_keyframe(true))
            .unwrap()
            .is_keyframe
    );

    // Subsequent periodic IDRs fire on distinct ticks offset by 3 frames.
    let mut a_idrs = Vec::new();
    let mut b_idrs = Vec::new();
    for tick in 1..=8 {
        if track_a
            .encode(EncodeRequest::new(planes64))
            .unwrap()
            .is_keyframe
        {
            a_idrs.push(tick);
        }
        if track_b
            .encode(EncodeRequest::new(planes64))
            .unwrap()
            .is_keyframe
        {
            b_idrs.push(tick);
        }
    }
    assert_eq!(a_idrs, vec![6]);
    assert_eq!(b_idrs, vec![3]);

    // Sub-1-fps dynamic transport cadence (`0.5` fps) clamps to `1.0` fps instead
    // of being silently ignored.
    let mut low_fps_rc = RateController::new(
        &EncoderConfig::new()
            .with_fps(30)
            .with_target_bitrate_bps(64_000),
    );
    low_fps_rc.apply_target(RateControlTarget::new(64_000, 0.5));
    match low_fps_rc {
        RateController::Bitrate { fps, .. } => assert_eq!(fps, 1.0),
        RateController::ConstantQp { .. } => unreachable!(),
    }
}

/// Construct a `QP=6` high-frequency pseudo-random checkerboard frame where every
/// single quantized DCT coefficient stays well below `MAX_CAVLC_ABS_LEVEL = 2040`
/// (`|level| <= 450`), yet all 27 luma + chroma residual blocks carry dense non-zero
/// AC levels that would exceed ITU-T H.264 Annex A §A.3.1(h)'s `3,200`-bit
/// `macroblock_layer()` ceiling unless redirected to `I_PCM`.
fn make_high_freq_bit_budget_frame(w: usize, h: usize, seed: u32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut y = vec![128u8; w * h];
    let cw = w / 2;
    let ch = h / 2;
    let mut u = vec![128u8; cw * ch];
    let mut v = vec![128u8; cw * ch];
    for r in 0..h {
        for c in 0..w {
            let hsh = (r as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add((c as u32).wrapping_mul(2_246_822_519))
                .wrapping_add(seed.wrapping_mul(3_266_489_917));
            let parity = if ((r ^ c) & 1) == 0 { 220u8 } else { 36u8 };
            y[r * w + c] = parity ^ ((hsh >> 25) as u8 & 0x3F);
        }
    }
    for r in 0..ch {
        for c in 0..cw {
            let hsh = (r as u32)
                .wrapping_mul(1_597_334_677)
                .wrapping_add((c as u32).wrapping_mul(3_812_015_801))
                .wrapping_add(seed.wrapping_mul(977_711_353));
            let parity = if ((r ^ c) & 1) == 0 { 216u8 } else { 40u8 };
            u[r * cw + c] = parity ^ ((hsh >> 26) as u8 & 0x3F);
            v[r * cw + c] = (255 - parity) ^ ((hsh >> 19) as u8 & 0x3F);
        }
    }
    (y, u, v)
}

#[test]
fn qp6_high_frequency_noise_enforces_3200_bit_mb_ceiling_via_ipcm() {
    let (w, h) = (64usize, 32usize); // 4 x 2 = 8 MBs
    let mut enc = Encoder::new(
        EncoderConfig::new()
            .with_slice_rows(1)
            .with_constant_qp(6)
            .with_keyframe_interval(4),
    )
    .unwrap();

    let (y0, u0, v0) = make_high_freq_bit_budget_frame(w, h, 1);
    let (y1, u1, v1) = make_high_freq_bit_budget_frame(w, h, 2);
    let mut stream = Vec::new();

    let au0 = enc
        .encode(EncodeRequest::new(I420Planes::contiguous(
            w as u32, h as u32, &y0, &u0, &v0,
        )))
        .unwrap();
    assert_eq!(
        au0.stats.ipcm_mbs, 8,
        "all 8 dense high-frequency QP=6 IDR MBs must fall back to I_PCM under §A.3.1(h), got {:?}",
        au0.stats
    );
    stream.extend_from_slice(au0.annex_b);
    let exp0 = enc.copy_current_reference_cropped().unwrap();

    let au1 = enc
        .encode(EncodeRequest::new(I420Planes::contiguous(
            w as u32, h as u32, &y1, &u1, &v1,
        )))
        .unwrap();
    assert_eq!(
        au1.stats.ipcm_mbs, 8,
        "all 8 dense high-frequency QP=6 Inter MBs must fall back to I_PCM under §A.3.1(h), got {:?}",
        au1.stats
    );
    stream.extend_from_slice(au1.annex_b);
    let exp1 = enc.copy_current_reference_cropped().unwrap();

    if let Some(ffmpeg) = require_or_find_ffmpeg() {
        let decoded = decode_with_ffmpeg(ffmpeg, &stream, w, h);
        let ly = w * h;
        let lc = (w / 2) * (h / 2);
        let frame_bytes = ly + 2 * lc;
        assert_eq!(decoded.len(), 2 * frame_bytes);
        for (idx, (ey, eu, ev)) in [exp0, exp1].iter().enumerate() {
            let base = idx * frame_bytes;
            assert_eq!(&decoded[base..base + ly], ey.as_slice());
            assert_eq!(&decoded[base + ly..base + ly + lc], eu.as_slice());
            assert_eq!(&decoded[base + ly + lc..base + frame_bytes], ev.as_slice());
        }
    }
}

#[test]
fn encode_planar_bands_matches_encode_bit_for_bit_across_padded_borders_and_ipcm() {
    for &(w, h, qp) in &[(212usize, 120usize, 26u8), (320, 180, 32), (54, 38, 6)] {
        let cfg = EncoderConfig::new()
            .with_slice_rows(2)
            .with_constant_qp(qp)
            .with_keyframe_interval(4);
        let mut ref_enc = Encoder::new(cfg).unwrap();
        let mut band_enc = Encoder::new(cfg).unwrap();

        for (step_idx, &(px, py, force_kf, prior)) in [
            (0, 0, false, None),
            (0, 0, false, None),
            (6, -4, false, Some((6i16, -4i16))),
            (15, 3, true, None),
            (19, 1, false, Some((4, -2))),
        ]
        .iter()
        .enumerate()
        {
            let (y, u, v) = if qp == 6 {
                make_ipcm_and_neighbor_frame(w, h, step_idx)
            } else {
                make_textured_frame(w, h, 32 + px, 32 + py, Some((8 + step_idx * 2, 6)))
            };
            let planes = I420Planes::contiguous(w as u32, h as u32, &y, &u, &v);
            let req = EncodeRequest::new(planes)
                .with_force_keyframe(force_kf)
                .with_motion_prior(MotionPrior::from_optional_pixels(prior));
            let expected = ref_enc.encode(req).unwrap();
            if qp == 6 && expected.is_keyframe {
                assert!(
                    expected.stats.ipcm_mbs >= 2 && expected.stats.intra_mbs >= 4,
                    "expected QP=6 IDR band test to cover I_PCM + nC=16 neighbors, got {:?}",
                    expected.stats
                );
            }

            let actual = band_enc
                .encode_planar_bands(w as u32, h as u32, req.options(), |band| {
                    let bw = band.width() as usize;
                    let y0 = band.y_offset() as usize;
                    let rows = band.rows() as usize;
                    let ys = band.y_stride();
                    for r in 0..rows {
                        band.y[r * ys..r * ys + bw]
                            .copy_from_slice(&y[(y0 + r) * bw..(y0 + r + 1) * bw]);
                    }
                    let cw = band.chroma_width() as usize;
                    let cy0 = band.chroma_y_offset() as usize;
                    let us = band.u_stride();
                    let vs = band.v_stride();
                    for cr in 0..(band.chroma_rows() as usize) {
                        band.u[cr * us..cr * us + cw]
                            .copy_from_slice(&u[(cy0 + cr) * cw..(cy0 + cr + 1) * cw]);
                        band.v[cr * vs..cr * vs + cw]
                            .copy_from_slice(&v[(cy0 + cr) * cw..(cy0 + cr + 1) * cw]);
                    }
                })
                .unwrap();
            assert_eq!(actual.stats, expected.stats);
            assert_eq!(actual.annex_b, expected.annex_b);
        }
    }
}

/// Construct a `QP=6` frame that deterministically triggers `I_PCM` on MB `(1, mb_y)`
/// (via a `0 -> 255` step from MB `(0, mb_y)` that drives `4x4` Hadamard DC past
/// `MAX_CAVLC_ABS_LEVEL = 2040`), surrounded by textured mid-high MBs at `(2, mb_y)`
/// (right neighbor) and `(1, mb_y + 1)` (bottom neighbor) so regular coded `I_16x16`
/// CAVLC blocks observe `nC = 16` from both `left_nz` and `top_nz`. Chroma carries all
/// four Annex-B EPB patterns (`00 00 00..03`) and ends `I_PCM` blocks with `00 00`.
fn make_ipcm_and_neighbor_frame(w: usize, h: usize, phase: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let (mut y, mut u, mut v) = make_textured_frame(w, h, (phase as i32) * 5, 0, None);
    for r in 0..h {
        let mb_y = r / 16;
        for c in 0..w {
            let mb_x = c / 16;
            if (mb_y & 1) == 0 && mb_x == 0 {
                y[r * w + c] = 0;
            } else if (mb_y & 1) == 0 && mb_x == 1 {
                y[r * w + c] = 255;
            } else {
                // Keep textured neighbors close enough to 255 that they code as
                // regular `I_16x16` with non-zero AC blocks reading `nC = 16`.
                let pat = ((r * 7 + c * 11 + phase * 13) & 31) as u8;
                y[r * w + c] = 192 + pat;
            }
        }
    }
    const EPB_PATTERN: [u8; 12] = [0, 0, 0, 0, 0, 1, 0, 0, 2, 0, 0, 3];
    let cw = w / 2;
    let ch = h / 2;
    for r in 0..ch {
        for c in 0..cw {
            let idx = r * cw + c;
            u[idx] = EPB_PATTERN[(idx + phase) % EPB_PATTERN.len()];
            // End chroma 8x8 rows on `0x00, 0x00` to exercise EPB across `I_PCM` exit.
            v[idx] = if (c & 7) >= 6 {
                0
            } else {
                EPB_PATTERN[(idx + 3 + phase) % EPB_PATTERN.len()]
            };
        }
    }
    (y, u, v)
}

#[test]
fn tiny_and_extreme_slice_geometries_decode_bit_exact_with_ffmpeg() {
    let cases: &[(usize, usize, u16, u8)] = &[
        (2, 2, 1, 24),
        (4, 4, 1, 24),
        (6, 6, 1, 24),
        (16, 16, 1, 24),
        (16, 48, 1, 26),
        (48, 16, 1, 26),
        // 5x5 MBs (`mb_w % 4 == 1`, `4+1` IDR wavefront strip, multi-word CAVLC):
        (80, 80, 5, 10),
        (128, 1040, 1, 30), // 65 slices (> 64 compaction blockDim.x)
        (16, 4096, 1, 32),  // 256 slices (kMaxSlices)
        (4096, 32, 1, 32),  // 256 MBs wide (kMaxMbWidth)
    ];
    for &(w, h, slice_rows, qp) in cases {
        let mut enc = Encoder::new(
            EncoderConfig::new()
                .with_backend(EncoderBackend::Simd)
                .with_slice_rows(slice_rows)
                .with_constant_qp(qp)
                .with_fps(15),
        )
        .unwrap();
        let mut stream = Vec::new();
        let mut expected_refs = Vec::new();
        for step in 0..3usize {
            let (y, u, v) = make_textured_frame(w, h, (step as i32) * 3, -(step as i32), None);
            let au = enc
                .encode(EncodeRequest::new(I420Planes::contiguous(
                    w as u32, h as u32, &y, &u, &v,
                )))
                .unwrap();
            let expected_slices = (h.div_ceil(16)).div_ceil(usize::from(slice_rows));
            let expected_nals = if au.is_keyframe {
                expected_slices + 2
            } else {
                expected_slices
            };
            assert_eq!(au.nal_units().count(), expected_nals);
            stream.extend_from_slice(au.annex_b);
            expected_refs.push(enc.copy_current_reference_cropped().unwrap());
        }
        if let Some(ffmpeg) = require_or_find_ffmpeg() {
            let decoded = decode_with_ffmpeg(ffmpeg, &stream, w, h);
            let ly = w * h;
            let lc = (w / 2) * (h / 2);
            let frame_bytes = ly + 2 * lc;
            assert_eq!(decoded.len(), expected_refs.len() * frame_bytes);
            for (idx, (ey, eu, ev)) in expected_refs.iter().enumerate() {
                let base = idx * frame_bytes;
                assert_eq!(&decoded[base..base + ly], ey.as_slice());
                assert_eq!(&decoded[base + ly..base + ly + lc], eu.as_slice());
                assert_eq!(&decoded[base + ly + lc..base + frame_bytes], ev.as_slice());
            }
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_backend_is_bit_identical_to_simd_across_all_modes_and_resolutions() {
    // Invalid CUDA device ordinal fails cleanly at first encode without corrupting device 0.
    let mut bad_dev = Encoder::new(
        EncoderConfig::new()
            .with_backend(EncoderBackend::Cuda)
            .with_cuda_device(999),
    )
    .unwrap();
    let (yb, ub, vb) = (
        vec![128u8; 32 * 32],
        vec![128u8; 16 * 16],
        vec![128u8; 16 * 16],
    );
    let bad_err = bad_dev
        .encode(EncodeRequest::new(I420Planes::contiguous(
            32, 32, &yb, &ub, &vb,
        )))
        .expect_err("out-of-range cuda_device must fail");
    assert!(
        matches!(&bad_err, Error::CudaError(msg) if msg.contains("NanoH264DeviceOrdinalOutOfRange")),
        "expected descriptive device-ordinal error, got {bad_err:?}"
    );

    // Exercise both integrated zero-copy UVA (`false`) and discrete-GPU pinned DMA (`true`)
    // across macroblock-aligned, cropped, and `QP=6` `I_PCM` + `nC=16` neighbor frames.
    for &force_pinned_dma in &[false, true] {
        for &(w, h, qp) in &[(320usize, 192usize, 26u8), (212, 120, 34), (64, 48, 6)] {
            let mut simd_enc = Encoder::new(
                EncoderConfig::new()
                    .with_backend(EncoderBackend::Simd)
                    .with_slice_rows(2)
                    .with_constant_qp(qp)
                    .with_keyframe_interval(5),
            )
            .unwrap();
            let mut cuda_enc = Encoder::new(
                EncoderConfig::new()
                    .with_backend(EncoderBackend::Cuda)
                    .with_cuda_device(0)
                    .with_slice_rows(2)
                    .with_constant_qp(qp)
                    .with_keyframe_interval(5),
            )
            .unwrap();
            cuda_enc.test_force_pinned_dma = force_pinned_dma;

            let steps = [
                (0, 0, Some((16usize, 12usize)), false, None),
                (0, 0, Some((16, 12)), false, None),
                (7, -5, Some((24, 16)), false, Some((7i16, -5i16))),
                (55, -5, Some((28, 16)), false, Some((50, 0))),
                (55, -5, None, true, None),
                (59, -2, Some((12, 20)), false, Some((4, 3))),
            ];
            for (step_idx, &(px, py, mbox, force_kf, prior)) in steps.iter().enumerate() {
                let (y, u, v) = if qp == 6 {
                    make_ipcm_and_neighbor_frame(w, h, step_idx)
                } else {
                    make_textured_frame(w, h, 48 + px, 48 + py, mbox)
                };
                let planes = I420Planes::contiguous(w as u32, h as u32, &y, &u, &v);
                let req = EncodeRequest::new(planes)
                    .with_force_keyframe(force_kf)
                    .with_motion_prior(MotionPrior::from_optional_pixels(prior));
                let s_au = simd_enc.encode(req).unwrap();
                let c_au = cuda_enc
                    .encode_planar_bands(w as u32, h as u32, req.options(), |band| {
                        let bw = band.width() as usize;
                        let y0 = band.y_offset() as usize;
                        let rows = band.rows() as usize;
                        let ys = band.y_stride();
                        for r in 0..rows {
                            band.y[r * ys..r * ys + bw]
                                .copy_from_slice(&y[(y0 + r) * bw..(y0 + r + 1) * bw]);
                        }
                        let cw = band.chroma_width() as usize;
                        let cy0 = band.chroma_y_offset() as usize;
                        let us = band.u_stride();
                        let vs = band.v_stride();
                        for cr in 0..(band.chroma_rows() as usize) {
                            band.u[cr * us..cr * us + cw]
                                .copy_from_slice(&u[(cy0 + cr) * cw..(cy0 + cr + 1) * cw]);
                            band.v[cr * vs..cr * vs + cw]
                                .copy_from_slice(&v[(cy0 + cr) * cw..(cy0 + cr + 1) * cw]);
                        }
                    })
                    .unwrap();
                if qp == 6 && s_au.is_keyframe {
                    assert!(
                        c_au.stats.ipcm_mbs >= 2,
                        "expected I_PCM across multiple slices on QP=6 IDR, got {:?}",
                        c_au.stats
                    );
                    assert!(
                        c_au.stats.intra_mbs >= 4,
                        "expected regular I_16x16 neighbors reading nC=16 after I_PCM, got {:?}",
                        c_au.stats
                    );
                }
                assert_eq!(s_au.stats, c_au.stats);
                assert_eq!(s_au.global_mv_px, c_au.global_mv_px);
                assert_eq!(s_au.nal_ranges, c_au.nal_ranges);
                assert_eq!(s_au.annex_b, c_au.annex_b);
            }
            assert!(cuda_enc.cuda_stream_priority().is_some());
            assert_eq!(cuda_enc.cuda_device(), Some(0));
        }
    }

    // Multi-stream concurrency regression test (covering multi-stream isolation
    // across concurrent encoder threads).
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for stream_idx in 0..4usize {
            handles.push(s.spawn(move || {
                let mut simd_enc = Encoder::new(
                    EncoderConfig::new()
                        .with_backend(EncoderBackend::Simd)
                        .with_constant_qp(26),
                )
                .unwrap();
                let mut cuda_enc = Encoder::new(
                    EncoderConfig::new()
                        .with_backend(EncoderBackend::Cuda)
                        .with_constant_qp(26),
                )
                .unwrap();
                for tick in 0..12i32 {
                    let (y, u, v) = make_textured_frame(
                        212,
                        120,
                        (stream_idx as i32) * 11 + tick * 3,
                        tick * 2,
                        Some(((tick as usize * 4) % 120, 16)),
                    );
                    let req = EncodeRequest::new(I420Planes::contiguous(212, 120, &y, &u, &v));
                    let expected = simd_enc.encode(req).unwrap();
                    let actual = cuda_enc.encode(req).unwrap();
                    assert_eq!(actual.global_mv_px, expected.global_mv_px);
                    assert_eq!(actual.nal_ranges, expected.nal_ranges);
                    assert_eq!(actual.annex_b, expected.annex_b);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_slice_overflow_grow_and_repack_matches_simd_bit_for_bit() {
    // Force an intentionally tiny initial slice slot (64 B) with a flat uniform IDR
    // followed by a high-contrast textured Inter frame so BOTH IDR and Inter are
    // verified to grow `slice_slot_bytes` and re-pack directly from intact device
    // `d_mb_scratch`, tested across both `MappedZeroCopy` and `PinnedDma` paths.
    for &force_pinned_dma in &[false, true] {
        let (w, h, qp) = (320usize, 192usize, 22u8);
        let cfg_simd = EncoderConfig::new()
            .with_backend(EncoderBackend::Simd)
            .with_slice_rows(4)
            .with_constant_qp(qp)
            .with_keyframe_interval(10);
        let cfg_cuda = cfg_simd.with_backend(EncoderBackend::Cuda);
        let mut simd_enc = Encoder::new(cfg_simd).unwrap();
        let mut cuda_enc = Encoder::new(cfg_cuda).unwrap();
        cuda_enc.test_initial_slice_slot_bytes = 64;
        cuda_enc.test_force_pinned_dma = force_pinned_dma;

        // Step 0: flat uniform IDR (`80 MBs/slice` -> ~88-90 B/slice > 64 B -> triggers grow #1
        // to 128 B, staying well below Step 1's textured Inter slice size).
        let flat_y = vec![128u8; w * h];
        let flat_u = vec![128u8; (w / 2) * (h / 2)];
        let flat_v = vec![128u8; (w / 2) * (h / 2)];
        let req0 = EncodeRequest::new(I420Planes::contiguous(
            w as u32, h as u32, &flat_y, &flat_u, &flat_v,
        ));
        let s0 = simd_enc.encode(req0).unwrap();
        let c0 = cuda_enc.encode(req0).unwrap();
        assert_eq!(c0.stats, s0.stats);
        assert_eq!(c0.nal_ranges, s0.nal_ranges);
        assert_eq!(c0.annex_b, s0.annex_b);
        let slot_after_idr = cuda_enc.cuda_slice_slot_bytes().unwrap();
        assert!(
            slot_after_idr > 64,
            "expected IDR to trigger slice-slot growth (force_pinned_dma={force_pinned_dma}), got {slot_after_idr}"
        );

        // Step 1: heavily textured Inter frame (exceeds `slot_after_idr` -> triggers grow #2
        // on the Inter path directly from intact `d_inter_headers` + `d_inter_coeffs`).
        let (y1, u1, v1) = make_textured_frame(w, h, 34, 20, Some((20, 12)));
        let req1 = EncodeRequest::new(I420Planes::contiguous(w as u32, h as u32, &y1, &u1, &v1))
            .with_motion_prior(MotionPrior::from_pixels(10, -4));
        let s1 = simd_enc.encode(req1).unwrap();
        let c1 = cuda_enc.encode(req1).unwrap();
        assert_eq!(c1.stats, s1.stats);
        assert_eq!(c1.global_mv_px, s1.global_mv_px);
        assert_eq!(c1.nal_ranges, s1.nal_ranges);
        assert_eq!(c1.annex_b, s1.annex_b);
        let slot_after_inter = cuda_enc.cuda_slice_slot_bytes().unwrap();
        assert!(
            slot_after_inter > slot_after_idr,
            "expected Inter to trigger a second slice-slot growth (force_pinned_dma={force_pinned_dma}): {slot_after_idr} -> {slot_after_inter}"
        );
        assert_eq!(
            cuda_enc.copy_current_reference_cropped(),
            simd_enc.copy_current_reference_cropped()
        );

        // Step 2: follow-up Inter verifies the grown slot works cleanly on steady-state ticks.
        let (y2, u2, v2) = make_textured_frame(w, h, 46, 16, Some((28, 12)));
        let req2 = EncodeRequest::new(I420Planes::contiguous(w as u32, h as u32, &y2, &u2, &v2))
            .with_motion_prior(MotionPrior::from_pixels(12, -4));
        let s2 = simd_enc.encode(req2).unwrap();
        let c2 = cuda_enc.encode(req2).unwrap();
        assert_eq!(c2.stats, s2.stats);
        assert_eq!(c2.global_mv_px, s2.global_mv_px);
        assert_eq!(c2.nal_ranges, s2.nal_ranges);
        assert_eq!(c2.annex_b, s2.annex_b);
        assert_eq!(
            cuda_enc.copy_current_reference_cropped(),
            simd_enc.copy_current_reference_cropped()
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_adversarial_epb_slice_geometries_pan_and_resize_match_simd() {
    // 1. Slice geometry sweeps (`slice_rows = 1`, `3`, and single-slice `64`) + extreme QPs
    //    (QP 6 `I_PCM` + `nC=16` neighbors + all four `00 00 00..03` EPB runs, QP 50 trailing
    //    `mb_skip_run`) + tiny (`2x2`..`16x16`) and extreme slice counts (`65`, `256`, `mb_w=256`).
    for &slice_rows in &[1u16, 3, 64] {
        for &(w, h, qp) in &[(54usize, 38usize, 6u8), (100, 68, 50), (212, 120, 26)] {
            let cfg_simd = EncoderConfig::new()
                .with_backend(EncoderBackend::Simd)
                .with_slice_rows(slice_rows)
                .with_constant_qp(qp)
                .with_keyframe_interval(8);
            let mut simd_enc = Encoder::new(cfg_simd).unwrap();
            let mut cuda_enc = Encoder::new(cfg_simd.with_backend(EncoderBackend::Cuda)).unwrap();

            let mut cuda_stream = Vec::new();
            let mut expected_refs = Vec::new();
            for step in 0..4usize {
                let (y, u, v) = if qp == 6 {
                    make_ipcm_and_neighbor_frame(w, h, step)
                } else {
                    make_textured_frame(w, h, (step as i32) * 5, -(step as i32) * 3, Some((8, 8)))
                };
                let req =
                    EncodeRequest::new(I420Planes::contiguous(w as u32, h as u32, &y, &u, &v));
                let s_au = simd_enc.encode(req).unwrap();
                let c_au = cuda_enc.encode(req).unwrap();
                assert_eq!(c_au.stats, s_au.stats);
                assert_eq!(c_au.global_mv_px, s_au.global_mv_px);
                assert_eq!(c_au.nal_ranges, s_au.nal_ranges);
                assert_eq!(c_au.annex_b, s_au.annex_b);
                if qp == 6 && step == 0 {
                    assert!(
                        c_au.stats.ipcm_mbs >= 2,
                        "expected QP=6 IDR to trigger I_PCM (slice_rows={slice_rows}), got {:?}",
                        c_au.stats
                    );
                    assert!(
                        c_au.stats.intra_mbs >= 4,
                        "expected regular I_16x16 neighbors observing nC=16 after I_PCM, got {:?}",
                        c_au.stats
                    );
                    assert!(
                        c_au.annex_b.windows(3).any(|win| win == [0x00, 0x00, 0x03]),
                        "expected 0x000003 emulation-prevention bytes in QP=6 I_PCM stream"
                    );
                }
                cuda_stream.extend_from_slice(c_au.annex_b);
                expected_refs.push(cuda_enc.copy_current_reference_cropped().unwrap());
            }

            if let Some(ffmpeg) = require_or_find_ffmpeg() {
                let decoded = decode_with_ffmpeg(ffmpeg, &cuda_stream, w, h);
                let ly = w * h;
                let lc = (w / 2) * (h / 2);
                let frame_bytes = ly + 2 * lc;
                assert_eq!(decoded.len(), expected_refs.len() * frame_bytes);
                for (idx, (ey, eu, ev)) in expected_refs.iter().enumerate() {
                    let base = idx * frame_bytes;
                    assert_eq!(&decoded[base..base + ly], ey.as_slice());
                    assert_eq!(&decoded[base + ly..base + ly + lc], eu.as_slice());
                    assert_eq!(&decoded[base + ly + lc..base + 2 * lc + ly], ev.as_slice());
                }
            }
        }
    }

    // 2. Tiny frames (`tw < 8 || th < 8`, max crop offsets) and extreme slice/width bounds
    //    (`num_slices = 65 > 64`, `num_slices = 256 = kMaxSlices`, `mb_w = 256 = kMaxMbWidth`).
    for &(w, h, slice_rows, qp) in &[
        (2usize, 2usize, 1u16, 24u8),
        (4, 4, 1, 24),
        (6, 6, 1, 24),
        (16, 16, 1, 24),
        (80, 80, 5, 10),
        (128, 1040, 1, 30),
        (16, 4096, 1, 32),
        (4096, 32, 1, 32),
    ] {
        let cfg_simd = EncoderConfig::new()
            .with_backend(EncoderBackend::Simd)
            .with_slice_rows(slice_rows)
            .with_constant_qp(qp)
            .with_fps(15);
        let mut simd_enc = Encoder::new(cfg_simd).unwrap();
        let mut cuda_enc = Encoder::new(cfg_simd.with_backend(EncoderBackend::Cuda)).unwrap();
        for step in 0..3usize {
            let (y, u, v) = make_textured_frame(w, h, (step as i32) * 3, -(step as i32), None);
            let req = EncodeRequest::new(I420Planes::contiguous(w as u32, h as u32, &y, &u, &v));
            let s_au = simd_enc.encode(req).unwrap();
            let c_au = cuda_enc.encode(req).unwrap();
            assert_eq!(c_au.stats, s_au.stats);
            assert_eq!(c_au.global_mv_px, s_au.global_mv_px);
            assert_eq!(c_au.nal_ranges, s_au.nal_ranges);
            assert_eq!(c_au.annex_b, s_au.annex_b);
        }
    }

    // 3. Wide +260 px pan prior + mid-stream geometry transitions on the same encoder.
    let cfg_simd = EncoderConfig::new()
        .with_backend(EncoderBackend::Simd)
        .with_slice_rows(4)
        .with_constant_qp(26);
    let mut simd_enc = Encoder::new(cfg_simd).unwrap();
    let mut cuda_enc = Encoder::new(cfg_simd.with_backend(EncoderBackend::Cuda)).unwrap();
    for &(w, h, pan_x, prior_x) in &[
        (1280usize, 320usize, 0i32, None),
        (1280, 320, 260, Some(256i16)),
        (212, 120, 0, None),
        (212, 120, -12, Some(-10)),
        (64, 48, 0, None),
        (64, 48, 4, None),
    ] {
        let (y, u, v) = make_textured_frame(w, h, pan_x, 0, None);
        let req = EncodeRequest::new(I420Planes::contiguous(w as u32, h as u32, &y, &u, &v))
            .with_motion_prior(MotionPrior::from_optional_pixels(
                prior_x.map(|px| (px, 0i16)),
            ));
        let s_au = simd_enc.encode(req).unwrap();
        let c_au = cuda_enc.encode(req).unwrap();
        assert_eq!(c_au.stats, s_au.stats);
        assert_eq!(c_au.global_mv_px, s_au.global_mv_px);
        assert_eq!(c_au.nal_ranges, s_au.nal_ranges);
        assert_eq!(c_au.annex_b, s_au.annex_b);
    }

    // 4. ITU-T H.264 §A.3.1(h) 3,200-bit macroblock ceiling parity (`|level| < 2040`,
    //    `total_mb_bits > 3,200`) across both IDR and Inter frames + FFmpeg decode.
    {
        let (w, h) = (80usize, 48usize); // 5 x 3 = 15 MBs (`mb_w % 4 == 1`)
        let cfg_s = EncoderConfig::new()
            .with_backend(EncoderBackend::Simd)
            .with_slice_rows(2)
            .with_constant_qp(6)
            .with_keyframe_interval(4);
        let mut s_enc = Encoder::new(cfg_s).unwrap();
        let mut c_enc = Encoder::new(cfg_s.with_backend(EncoderBackend::Cuda)).unwrap();
        let mut c_stream = Vec::new();
        for seed in 1..=3u32 {
            let (mut y, u, v) = make_high_freq_bit_budget_frame(w, h, seed);
            // Leave MB (2, 1) gentle so the frame mixes §A.3.1(h)-triggered `I_PCM`
            // blocks alongside regular coded `I_16x16` / `P_L0_16x16` neighbor blocks.
            for r in 16..32 {
                for c in 32..48 {
                    y[r * w + c] = 140 + (((r * 3 + c * 5 + seed as usize) & 7) as u8);
                }
            }
            let req = EncodeRequest::new(I420Planes::contiguous(w as u32, h as u32, &y, &u, &v));
            let s_au = s_enc.encode(req).unwrap();
            let c_au = c_enc.encode(req).unwrap();
            assert!(c_au.stats.ipcm_mbs >= 10, "got {:?}", c_au.stats);
            assert_eq!(c_au.stats, s_au.stats);
            assert_eq!(c_au.nal_ranges, s_au.nal_ranges);
            assert_eq!(c_au.annex_b, s_au.annex_b);
            c_stream.extend_from_slice(c_au.annex_b);
        }
        if let Some(ffmpeg) = require_or_find_ffmpeg() {
            let decoded = decode_with_ffmpeg(ffmpeg, &c_stream, w, h);
            assert_eq!(decoded.len(), 3 * (w * h * 3 / 2));
        }
    }
}
