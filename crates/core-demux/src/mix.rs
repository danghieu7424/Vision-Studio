//! 3-stream dubbing mix: `dub × dub_volume + vocals × original_volume + background × bg_volume`
//! with freeze-frame background continuity, optional automatic ducking and a soft limiter.
//!
//! Addressing the three production notes:
//! 1. Output always passes a `tanh` soft limiter (3 streams sum up to 2.45× and would clip).
//! 2. Background loops smoothly (crossfaded) through every `VideoFreezeSegment`, so the
//!    video freeze never cuts the music/SFX.
//! 3. Stems live in `<input_dir>/.tmp_<base_name>/Audio/`, so re-tuning volumes only re-mixes.

use anyhow::{Context, Result, bail};
use core_tts::VideoFreezeSegment;
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use serde::Serialize;
use std::f32::consts::FRAC_PI_2;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

pub const MIX_RENDER_VERSION: u32 = 2;

/// De-interleaved stereo audio kept in RAM.
#[derive(Debug, Clone)]
pub struct Stereo {
    pub sample_rate: u32,
    pub frames: Vec<[f32; 2]>,
}

impl Stereo {
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    pub fn duration_ms(&self) -> u64 {
        if self.sample_rate == 0 {
            return 0;
        }
        (self.frames.len() as u64 * 1000) / self.sample_rate as u64
    }
}

/// Volume / ducking / limiter configuration of the final mix.
#[derive(Debug, Clone, Copy)]
pub struct MixConfig {
    /// Volume of the Vietnamese TTS dub (default `1.1`).
    pub dub_volume: f32,
    /// Kept-fraction of the original voice so the room still feels natural (default `0.15`).
    pub original_vocal_volume: f32,
    /// Original background (music + SFX) volume (default `1.2`).
    pub background_volume: f32,
    /// Enable sidechain-style ducking of the background while the dub speaks.
    pub ducking: bool,
    /// Background volume while speech is detected (default `0.85`).
    pub duck_volume: f32,
    /// Soft-limiter knee (0.0..1.0, default `0.9`).
    pub limiter_threshold: f32,
    /// Loop length used to bridge video freezes (default `500` ms).
    pub freeze_loop_ms: u64,
    /// Crossfade length used inside the freeze bridge (default `60` ms).
    pub freeze_crossfade_ms: u64,
}

impl Default for MixConfig {
    fn default() -> Self {
        Self {
            dub_volume: 1.1,
            original_vocal_volume: 0.15,
            background_volume: 1.2,
            ducking: true,
            duck_volume: 0.85,
            limiter_threshold: 0.9,
            freeze_loop_ms: 500,
            freeze_crossfade_ms: 60,
        }
    }
}

/// Measurements written next to the rendered mix for quality review.
#[derive(Debug, Clone, Serialize)]
pub struct MixStats {
    pub mix_version: u32,
    pub sample_rate: u32,
    pub duration_ms: u64,
    pub freeze_points: usize,
    pub total_freeze_ms: u64,
    pub dub_volume: f32,
    pub original_vocal_volume: f32,
    pub background_volume: f32,
    pub ducking: bool,
    pub duck_volume: f32,
    pub duck_active_ratio: f32,
    pub peak_before_limiter: f32,
    pub peak_after_limiter: f32,
    pub samples_over_0dbfs: u64,
    pub rms_dub: f32,
    pub rms_original_vocals: f32,
    pub rms_background: f32,
    pub rms_mix: f32,
}

/// Read a WAV (PCM16/PCM32/float32, mono or stereo) as stereo `f32`.
pub fn read_wav_stereo(path: &Path) -> Result<Stereo> {
    let mut reader = WavReader::open(path)
        .with_context(|| format!("Không đọc được WAV '{}'", path.display()))?;
    let spec = reader.spec();
    let channels = spec.channels as usize;
    if channels == 0 || channels > 2 {
        bail!(
            "WAV '{}' có {} kênh, chỉ hỗ trợ mono/stereo",
            path.display(),
            channels
        );
    }

    let interleaved: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()?,
        (SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|s| s.map(|v| f32::from(v) / 32_768.0))
            .collect::<std::result::Result<Vec<_>, _>>()?,
        (SampleFormat::Int, 32) => reader
            .samples::<i32>()
            .map(|s| s.map(|v| v as f32 / 2_147_483_648.0))
            .collect::<std::result::Result<Vec<_>, _>>()?,
        (fmt, bits) => bail!(
            "WAV '{}' dùng {:?} {}-bit, chưa hỗ trợ",
            path.display(),
            fmt,
            bits
        ),
    };

    let mut frames = Vec::with_capacity(interleaved.len() / channels);
    for chunk in interleaved.chunks_exact(channels) {
        frames.push(if channels == 1 {
            [chunk[0], chunk[0]]
        } else {
            [chunk[0], chunk[1]]
        });
    }

    Ok(Stereo {
        sample_rate: spec.sample_rate,
        frames,
    })
}

/// Write a 32-bit float WAV (keeps mix headroom without dithering artifacts).
pub fn write_wav_f32(path: &Path, audio: &Stereo) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let spec = WavSpec {
        channels: 2,
        sample_rate: audio.sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create(path, spec)
        .with_context(|| format!("Không tạo được WAV '{}'", path.display()))?;
    for frame in &audio.frames {
        writer.write_sample(frame[0])?;
        writer.write_sample(frame[1])?;
    }
    writer.finalize()?;
    Ok(())
}

/// Decode any audio file to stereo `f32` at `sample_rate` through FFmpeg's `f32le` pipe.
pub fn decode_to_stereo(path: &Path, sample_rate: u32) -> Result<Stereo> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args([
            "-f",
            "f32le",
            "-ac",
            "2",
            "-ar",
            &sample_rate.to_string(),
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .context("Không gọi được ffmpeg để giải mã audio")?;
    if !output.status.success() {
        bail!(
            "ffmpeg giải mã '{}' thất bại: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }

    let mut frames = Vec::with_capacity(output.stdout.len() / 8);
    for c in output.stdout.as_chunks::<8>().0 {
        frames.push([
            f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
            f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
        ]);
    }
    Ok(Stereo {
        sample_rate,
        frames,
    })
}

/// Convert a WAV to 44.1 kHz stereo PCM16 (the MDX-Net input format).
pub fn ensure_44k_stereo_wav(input: &Path, output: &Path) -> Result<()> {
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let status = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-i"])
        .arg(input)
        .args(["-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le"])
        .arg(output)
        .status()
        .context("Không gọi được ffmpeg để chuẩn hoá 44.1kHz")?;
    if !status.success() {
        bail!(
            "ffmpeg chuẩn hoá 44.1kHz thất bại (exit {:?})",
            status.code()
        );
    }
    Ok(())
}

/// Sort freeze segments by timestamp and merge those sharing the same millisecond.
pub fn normalize_freezes(freezes: &[VideoFreezeSegment]) -> Vec<VideoFreezeSegment> {
    let mut sorted = freezes.to_vec();
    sorted.sort_by_key(|f| f.at_original_ms);
    let mut merged: Vec<VideoFreezeSegment> = Vec::new();
    for f in sorted {
        if let Some(last) = merged.last_mut()
            && last.at_original_ms == f.at_original_ms
        {
            last.freeze_ms += f.freeze_ms;
            continue;
        }
        merged.push(f);
    }
    merged
}

fn ms_to_samples(ms: u64, sample_rate: u32) -> usize {
    ((ms as u128 * sample_rate as u128) / 1000) as usize
}

/// Bridge `pad_len` samples by looping the `loop_len` samples that end exactly at `cut`,
/// crossfading every repeat (and the entry/exit junctions) so the music never dips.
fn build_loop_pad(
    track: &[[f32; 2]],
    cut: usize,
    pad_len: usize,
    loop_len: usize,
    crossfade: usize,
) -> Vec<[f32; 2]> {
    if pad_len == 0 {
        return Vec::new();
    }
    let avail = cut.min(loop_len);
    if avail == 0 {
        return vec![[0.0f32; 2]; pad_len];
    }
    let src = &track[cut - avail..cut];
    let mut out: Vec<[f32; 2]> = Vec::with_capacity(pad_len);
    let take = avail.min(pad_len);
    out.extend_from_slice(&src[..take]);

    while out.len() < pad_len {
        let remaining = pad_len - out.len();
        let x = crossfade.min(avail / 2).min(remaining).min(out.len());
        if x == 0 {
            out.extend(std::iter::repeat_n(
                [0.0f32; 2],
                pad_len.saturating_sub(out.len()),
            ));
            break;
        }
        let start = out.len() - x;
        for i in 0..x {
            let theta = (i + 1) as f32 / (x + 1) as f32 * FRAC_PI_2;
            let prev = theta.cos().powi(2);
            let next = theta.sin().powi(2);
            let old = out[start + i];
            out[start + i] = [
                old[0] * prev + src[i][0] * next,
                old[1] * prev + src[i][1] * next,
            ];
        }
        let append = (pad_len - out.len()).min(avail - x);
        if append == 0 {
            break;
        }
        out.extend_from_slice(&src[x..x + append]);
    }
    out.truncate(pad_len);
    out
}

fn crossfade(a: [f32; 2], b: [f32; 2], theta: f32) -> [f32; 2] {
    let wa = theta.cos().powi(2);
    let wb = theta.sin().powi(2);
    [a[0] * wa + b[0] * wb, a[1] * wa + b[1] * wb]
}

/// Insert a looped, crossfaded background bridge at every freeze point.
/// Returns the extended track (length = original + Σ freeze) and the inserted milliseconds.
pub fn extend_for_freezes(
    track: &Stereo,
    freezes: &[VideoFreezeSegment],
    config: &MixConfig,
) -> (Stereo, u64) {
    let sr = track.sample_rate;
    let merged = normalize_freezes(freezes);
    let loop_len = ms_to_samples(config.freeze_loop_ms, sr).max(1024);
    let xfade = ms_to_samples(config.freeze_crossfade_ms, sr).max(1);

    let mut out: Vec<[f32; 2]> = Vec::with_capacity(track.frames.len());
    let mut cursor = 0usize;
    let mut inserted_ms = 0u64;

    for freeze in &merged {
        let cut = ms_to_samples(freeze.at_original_ms, sr).min(track.frames.len());
        let pad_len = ms_to_samples(freeze.freeze_ms, sr);
        if pad_len == 0 || cut < cursor {
            continue;
        }
        inserted_ms += freeze.freeze_ms;

        let blend = (xfade.min(pad_len / 2)).min(cut.saturating_sub(cursor));
        if blend < 2 || pad_len < 4 {
            out.extend_from_slice(&track.frames[cursor..cut]);
            out.extend_from_slice(&build_loop_pad(
                &track.frames,
                cut,
                pad_len,
                loop_len,
                xfade,
            ));
            cursor = cut;
            continue;
        }

        // Keep the complete pre-freeze track; the following crossfade is the
        // inserted bridge and must not consume source samples.
        out.extend_from_slice(&track.frames[cursor..cut]);
        let pad = build_loop_pad(&track.frames, cut, pad_len, loop_len, xfade);

        // Junction 1: crossfade the pre-freeze tail into the loop head.
        for (i, pad_frame) in pad.iter().enumerate().take(blend) {
            let theta = (i + 1) as f32 / (blend + 1) as f32 * FRAC_PI_2;
            out.push(crossfade(track.frames[cut - blend + i], *pad_frame, theta));
        }
        out.extend_from_slice(&pad[blend..pad_len - blend]);

        // Junction 2: crossfade the loop tail into the resumed background.
        let resume_end = (cut + blend).min(track.frames.len());
        if resume_end.saturating_sub(cut) == blend {
            for i in 0..blend {
                let theta = (i + 1) as f32 / (blend + 1) as f32 * FRAC_PI_2;
                out.push(crossfade(
                    pad[pad_len - blend + i],
                    track.frames[cut + i],
                    theta,
                ));
            }
            // The bridge is inserted after the original cut.  Keep the resume
            // samples in the output so the returned track gains exactly
            // `pad_len` samples instead of consuming the crossfade window.
            cursor = cut;
        } else {
            out.extend_from_slice(&pad[pad_len - blend..]);
            cursor = cut;
        }
    }

    out.extend_from_slice(&track.frames[cursor..]);
    (
        Stereo {
            sample_rate: sr,
            frames: out,
        },
        inserted_ms,
    )
}

/// Insert silence (with short fades) into the original-vocal track at every freeze point.
pub fn extend_with_silence(track: &Stereo, freezes: &[VideoFreezeSegment]) -> (Stereo, u64) {
    let sr = track.sample_rate;
    let merged = normalize_freezes(freezes);
    let fade = ms_to_samples(40, sr).max(1);

    let mut out: Vec<[f32; 2]> = Vec::with_capacity(track.frames.len());
    let mut cursor = 0usize;
    let mut inserted_ms = 0u64;

    for freeze in &merged {
        let cut = ms_to_samples(freeze.at_original_ms, sr).min(track.frames.len());
        let pad_len = ms_to_samples(freeze.freeze_ms, sr);
        if pad_len == 0 || cut < cursor {
            continue;
        }
        inserted_ms += freeze.freeze_ms;
        let fade_out = fade.min(cut - cursor);
        out.extend_from_slice(&track.frames[cursor..cut - fade_out]);
        for i in 0..fade_out {
            let g = 1.0 - (i + 1) as f32 / (fade_out + 1) as f32;
            let s = track.frames[cut - fade_out + i];
            out.push([s[0] * g, s[1] * g]);
        }
        out.extend(std::iter::repeat_n([0.0f32; 2], pad_len));
        let fade_in = fade.min(track.frames.len().saturating_sub(cut));
        for i in 0..fade_in {
            let g = (i + 1) as f32 / (fade_in + 1) as f32;
            let s = track.frames[cut + i];
            out.push([s[0] * g, s[1] * g]);
        }
        cursor = cut + fade_in;
    }

    out.extend_from_slice(&track.frames[cursor..]);
    (
        Stereo {
            sample_rate: sr,
            frames: out,
        },
        inserted_ms,
    )
}

fn duck_envelope(dub: &Stereo) -> Vec<f32> {
    let sr = dub.sample_rate.max(1) as f32;
    let attack = (-1.0f32 / (0.015 * sr)).exp();
    let release = (-1.0f32 / (0.350 * sr)).exp();
    let mut env = 0.0f32;
    dub.frames
        .iter()
        .map(|f| {
            let level = f[0].abs().max(f[1].abs());
            let target = if level > 0.02 { 1.0 } else { 0.0 };
            let coef = if target > env { attack } else { release };
            env = coef * env + (1.0 - coef) * target;
            env
        })
        .collect()
}

/// Transparent below `threshold`, asymptotic to ±1.0 above it (no hard clipping).
pub fn soft_limit(sample: f32, threshold: f32) -> f32 {
    let knee = threshold.clamp(0.1, 0.999);
    let magnitude = sample.abs();
    if magnitude <= knee {
        return sample;
    }
    let span = 1.0 - knee;
    (knee + span * ((magnitude - knee) / span).tanh()).copysign(sample)
}

fn rms(frames: impl Iterator<Item = f32>) -> f32 {
    let (sum, count) = frames.fold((0.0f64, 0u64), |(sum, count), s| {
        (sum + f64::from(s) * f64::from(s), count + 1)
    });
    if count == 0 {
        return 0.0;
    }
    (sum / count as f64).sqrt() as f32
}

/// Render the final dub mix. `dub` is optional (subtitle-only runs keep background + vocals).
pub fn render_mix(
    dub: Option<&Stereo>,
    vocals: &Stereo,
    background: &Stereo,
    freezes: &[VideoFreezeSegment],
    config: &MixConfig,
) -> Result<(Stereo, MixStats)> {
    render_mix_with_progress(dub, vocals, background, freezes, config, |_, _| {})
}

/// Render the final dub mix and report progress over its known frame count.
pub fn render_mix_with_progress<F>(
    dub: Option<&Stereo>,
    vocals: &Stereo,
    background: &Stereo,
    freezes: &[VideoFreezeSegment],
    config: &MixConfig,
    mut on_progress: F,
) -> Result<(Stereo, MixStats)>
where
    F: FnMut(usize, usize),
{
    let sr = background.sample_rate;
    if vocals.sample_rate != sr {
        bail!(
            "Sample rate lệch: vocals {} Hz vs background {} Hz",
            vocals.sample_rate,
            sr
        );
    }
    if let Some(d) = dub
        && d.sample_rate != sr
    {
        bail!(
            "Sample rate lệch: dub {} Hz vs background {} Hz",
            d.sample_rate,
            sr
        );
    }

    let (background_ext, inserted_ms) = extend_for_freezes(background, freezes, config);
    let (vocals_ext, _) = extend_with_silence(vocals, freezes);
    let dub_len = dub.map(|d| d.len()).unwrap_or(0);
    let total = background_ext.len().max(vocals_ext.len()).max(dub_len);

    let envelope = dub
        .filter(|_| config.ducking)
        .map(duck_envelope)
        .unwrap_or_default();
    let duck_span = config.duck_volume - config.background_volume;

    let mut frames = Vec::with_capacity(total);
    let mut peak_before = 0.0f32;
    let mut peak_after = 0.0f32;
    let mut over = 0u64;
    let mut duck_frames = 0u64;
    let report_every = (total / 100).max(1);
    if total > 0 {
        on_progress(0, total);
    }

    for i in 0..total {
        let d = dub
            .and_then(|dub| dub.frames.get(i).copied())
            .unwrap_or([0.0; 2]);
        let v = vocals_ext.frames.get(i).copied().unwrap_or([0.0; 2]);
        let b = background_ext.frames.get(i).copied().unwrap_or([0.0; 2]);

        let env = envelope.get(i).copied().unwrap_or(0.0);
        let bg_gain = if config.ducking {
            config.background_volume + duck_span * env
        } else {
            config.background_volume
        };
        if env > 0.5 {
            duck_frames += 1;
        }

        let mut out = [0.0f32; 2];
        for ch in 0..2 {
            let x =
                d[ch] * config.dub_volume + v[ch] * config.original_vocal_volume + b[ch] * bg_gain;
            peak_before = peak_before.max(x.abs());
            if x.abs() > 1.0 {
                over += 1;
            }
            let y = soft_limit(x, config.limiter_threshold);
            peak_after = peak_after.max(y.abs());
            out[ch] = y;
        }
        frames.push(out);
        if (i + 1) % report_every == 0 || i + 1 == total {
            on_progress(i + 1, total);
        }
    }

    let mix = Stereo {
        sample_rate: sr,
        frames,
    };
    let stats = MixStats {
        mix_version: MIX_RENDER_VERSION,
        sample_rate: sr,
        duration_ms: mix.duration_ms(),
        freeze_points: normalize_freezes(freezes).len(),
        total_freeze_ms: inserted_ms,
        dub_volume: config.dub_volume,
        original_vocal_volume: config.original_vocal_volume,
        background_volume: config.background_volume,
        ducking: config.ducking,
        duck_volume: config.duck_volume,
        duck_active_ratio: if total == 0 {
            0.0
        } else {
            duck_frames as f32 / total as f32
        },
        peak_before_limiter: peak_before,
        peak_after_limiter: peak_after,
        samples_over_0dbfs: over,
        rms_dub: dub
            .map(|d| rms(d.frames.iter().map(|f| f[0].abs().max(f[1].abs()))))
            .unwrap_or(0.0),
        rms_original_vocals: rms(vocals.frames.iter().map(|f| f[0].abs().max(f[1].abs()))),
        rms_background: rms(background.frames.iter().map(|f| f[0].abs().max(f[1].abs()))),
        rms_mix: rms(mix.frames.iter().map(|f| f[0].abs().max(f[1].abs()))),
    };

    Ok((mix, stats))
}

/// Encode the f32 mix to AAC (48 kHz) through an FFmpeg `f32le` pipe.
///
/// When `target_duration_sec` is provided, the output is hard-trimmed to exactly that length
/// so it matches the stretched video track and switching audio tracks in the MKV never desyncs.
pub fn encode_aac_pipe(
    audio: &Stereo,
    output: &Path,
    bitrate_kbps: u32,
    target_duration_sec: Option<f64>,
) -> Result<()> {
    encode_aac_pipe_with_progress(audio, output, bitrate_kbps, target_duration_sec, |_, _| {})
}

/// Encode AAC from the known frame count and report completed PCM input chunks.
pub fn encode_aac_pipe_with_progress<F>(
    audio: &Stereo,
    output: &Path,
    bitrate_kbps: u32,
    target_duration_sec: Option<f64>,
    mut on_progress: F,
) -> Result<()>
where
    F: FnMut(usize, usize),
{
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut args = vec![
        "-y".to_string(),
        "-v".to_string(),
        "error".to_string(),
        "-f".to_string(),
        "f32le".to_string(),
        "-ac".to_string(),
        "2".to_string(),
        "-ar".to_string(),
        audio.sample_rate.to_string(),
        "-i".to_string(),
        "pipe:0".to_string(),
        "-c:a".to_string(),
        "aac".to_string(),
        "-b:a".to_string(),
        format!("{}k", bitrate_kbps),
        "-ar".to_string(),
        "48000".to_string(),
    ];
    if let Some(dur) = target_duration_sec {
        args.push("-t".to_string());
        args.push(format!("{:.6}", dur));
    }
    args.push(output.to_string_lossy().to_string());

    let mut child = Command::new("ffmpeg")
        .args(&args)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("Không spawn được ffmpeg để encode AAC")?;

    {
        let stdin = child
            .stdin
            .as_mut()
            .context("ffmpeg stdin không khả dụng")?;
        let total_chunks = audio.frames.len().div_ceil(8192).max(1);
        let report_every = (total_chunks / 100).max(1);
        on_progress(0, total_chunks);
        for (index, chunk) in audio.frames.chunks(8192).enumerate() {
            let mut bytes = Vec::with_capacity(chunk.len() * 8);
            for frame in chunk {
                bytes.extend_from_slice(&frame[0].to_le_bytes());
                bytes.extend_from_slice(&frame[1].to_le_bytes());
            }
            stdin.write_all(&bytes)?;
            let completed_chunks = index + 1;
            if completed_chunks < total_chunks
                && (completed_chunks % report_every == 0 || completed_chunks == total_chunks - 1)
            {
                on_progress(completed_chunks, total_chunks);
            }
        }
    }

    let out = child.wait_with_output()?;
    if !out.status.success() {
        bail!(
            "ffmpeg encode AAC thất bại: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let total_chunks = audio.frames.len().div_ceil(8192).max(1);
    on_progress(total_chunks, total_chunks);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stereo(len: usize, sr: u32) -> Stereo {
        Stereo {
            sample_rate: sr,
            frames: (0..len)
                .map(|i| {
                    let s = ((i as f32) * 0.01).sin() * 0.5;
                    [s, -s]
                })
                .collect(),
        }
    }

    #[test]
    fn test_soft_limit_never_exceeds_unity() {
        for i in -1000..=1000 {
            let x = i as f32 / 100.0;
            let y = soft_limit(x, 0.9);
            assert!(y.abs() <= 1.0, "x={x} -> y={y}");
            if x.abs() <= 0.9 {
                assert!(
                    (y - x).abs() < 1e-6,
                    "limiter must be transparent below knee"
                );
            }
        }
    }

    #[test]
    fn render_mix_reports_frame_progress_through_completion() {
        let track = stereo(12, 48_000);
        let mut updates = Vec::new();
        let result = render_mix_with_progress(
            None,
            &track,
            &track,
            &[],
            &MixConfig::default(),
            |current, total| updates.push((current, total)),
        );

        assert!(result.is_ok());
        assert_eq!(updates.first(), Some(&(0, 12)));
        assert_eq!(updates.last(), Some(&(12, 12)));
    }

    #[test]
    fn test_freeze_bridge_preserves_duration_and_energy() {
        let sr = 48_000;
        let track = stereo(sr as usize, sr); // 1s
        let config = MixConfig::default();
        let freezes = vec![VideoFreezeSegment {
            at_original_ms: 500,
            freeze_ms: 300,
        }];
        let (extended, inserted) = extend_for_freezes(&track, &freezes, &config);
        assert_eq!(inserted, 300);
        assert_eq!(extended.len(), track.len() + sr as usize * 3 / 10);

        // The bridged region must not be silent.
        let pad_start = sr as usize / 2;
        let energy: f32 = extended.frames[pad_start..pad_start + sr as usize * 3 / 10]
            .iter()
            .map(|f| f[0].abs())
            .sum();
        assert!(energy > 0.1, "freeze bridge lost the background: {energy}");
    }

    #[test]
    fn test_silence_extension_keeps_exact_length() {
        let sr = 48_000;
        let track = stereo(sr as usize, sr);
        let freezes = vec![
            VideoFreezeSegment {
                at_original_ms: 200,
                freeze_ms: 100,
            },
            VideoFreezeSegment {
                at_original_ms: 600,
                freeze_ms: 250,
            },
        ];
        let (extended, inserted) = extend_with_silence(&track, &freezes);
        assert_eq!(inserted, 350);
        assert_eq!(
            extended.len(),
            track.len() + ((350u64 * sr as u64) / 1000) as usize
        );
    }

    #[test]
    fn test_duck_envelope_follows_speech() {
        let sr = 48_000;
        let mut frames = vec![[0.0f32; 2]; sr as usize]; // 1s silence
        for f in frames
            .iter_mut()
            .skip(sr as usize / 2)
            .take(sr as usize / 4)
        {
            *f = [0.8, 0.8];
        }
        let env = duck_envelope(&Stereo {
            sample_rate: sr,
            frames,
        });
        assert!(env[1000] < 0.01, "silence must not duck");
        assert!(env[sr as usize / 2 + 2000] > 0.9, "speech must duck");
        assert!(
            env[sr as usize - 1] < 0.6,
            "release must restore background"
        );
    }
}
