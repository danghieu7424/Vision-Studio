//! UVR MDX-Net 2-stem separation (`Kim_Vocal_2.onnx`) fully in-process: ONNX Runtime
//! (`ort`) for the network plus `rustfft` for UVR's STFT/iSTFT + chunk overlap-add.
//!
//! Follows `SeperateMDX` at UVR's defaults: 44.1 kHz stereo, periodic Hann window,
//! n_fft 7680 / hop 1024 → 3072 kept bins, 256-frame chunks, symmetric Hann chunk
//! weighting, `compensate = 1.009` and `background = mix − vocals × compensate`.

use crate::mix::Stereo;
use anyhow::{Context, Result, anyhow, bail};
use ort::{
    inputs,
    session::{Session, builder::GraphOptimizationLevel},
    value::Tensor,
};
use rustfft::{Fft, FftPlanner, num_complex::Complex};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// MDX-Net models operate on 44.1 kHz stereo.
pub const STEM_SAMPLE_RATE: u32 = 44_100;

/// MDX-Net STFT / chunking parameters (defaults = `Kim_Vocal_2`).
#[derive(Debug, Clone, Copy)]
pub struct MdxParams {
    pub n_fft: usize,
    pub hop: usize,
    pub dim_f: usize,
    pub dim_t: usize,
    pub compensate: f32,
}

impl Default for MdxParams {
    fn default() -> Self {
        Self {
            n_fft: 7680,
            hop: 1024,
            dim_f: 3072,
            dim_t: 256,
            compensate: 1.009,
        }
    }
}

/// Separated 2-stem output at 44.1 kHz.
#[derive(Debug, Clone)]
pub struct Stems {
    pub vocals: Stereo,
    pub background: Stereo,
    pub sample_rate: u32,
}

/// Run MDX-Net separation on a 44.1 kHz stereo mix.
pub fn separate_stems(
    mix: &Stereo,
    model_path: &Path,
    params: MdxParams,
    threads: usize,
) -> Result<Stems> {
    separate_stems_with_progress(mix, model_path, params, threads, |_, _| {})
}

/// Run MDX-Net separation and report `(completed_chunks, total_chunks)` as work advances.
pub fn separate_stems_with_progress<F>(
    mix: &Stereo,
    model_path: &Path,
    params: MdxParams,
    threads: usize,
    mut on_progress: F,
) -> Result<Stems>
where
    F: FnMut(usize, usize),
{
    let _ = ort::init().commit();

    if mix.sample_rate != STEM_SAMPLE_RATE {
        bail!(
            "MDX-Net cần audio {} Hz, nhận {} Hz",
            STEM_SAMPLE_RATE,
            mix.sample_rate
        );
    }
    if mix.frames.is_empty() {
        bail!("Audio đầu vào rỗng, không thể tách stem");
    }
    let n_samples = mix.frames.len();

    let trim = params.n_fft / 2;
    let chunk = params.hop * (params.dim_t - 1);
    let gen_size = chunk
        .checked_sub(2 * trim)
        .context("Tham số MDX không hợp lệ (chunk <= 2 * trim)")?;
    if gen_size == 0 {
        bail!("Tham số MDX không hợp lệ (gen_size = 0)");
    }

    let peak = mix
        .frames
        .iter()
        .fold(0.0f32, |m, f| m.max(f[0].abs()).max(f[1].abs()));
    let norm_gain = if peak > 0.9 { 0.9 / peak } else { 1.0 };
    let inv_gain = 1.0 / norm_gain;

    let rem = n_samples % gen_size;
    let pad_tail = if rem == 0 { 0 } else { gen_size - rem };
    let padded_len = trim + n_samples + pad_tail + trim;

    let mut mix_l = vec![0.0f32; padded_len];
    let mut mix_r = vec![0.0f32; padded_len];
    for (i, frame) in mix.frames.iter().enumerate() {
        mix_l[trim + i] = frame[0] * norm_gain;
        mix_r[trim + i] = frame[1] * norm_gain;
    }

    let stft = Stft::new(params.n_fft, params.hop);
    let chunk_window = symmetric_hann(chunk);

    let mut acc_vocals = vec![[0.0f32; 2]; padded_len];
    let mut divider = vec![0.0f32; padded_len];

    let total_chunks = if padded_len < chunk {
        0
    } else {
        (padded_len - chunk) / gen_size + 1
    };
    if total_chunks > 0 {
        on_progress(0, total_chunks);
    }
    tracing::info!(
        "[Demux] MDX-Net: {} mẫu, chunk {} mẫu, {} chunk ({} bin FFT)",
        n_samples,
        chunk,
        total_chunks,
        params.n_fft
    );

    let mut session = MdxSession::load(model_path, &params, threads)?;
    let started = Instant::now();
    let mut start = 0usize;
    let mut chunk_idx = 0usize;
    while start + chunk <= padded_len {
        let (frames_l, re_l, im_l) = stft.forward(&mix_l[start..start + chunk], params.dim_f);
        let (frames_r, re_r, im_r) = stft.forward(&mix_r[start..start + chunk], params.dim_f);
        if frames_l != params.dim_t || frames_r != params.dim_t {
            bail!(
                "STFT trả {} frame, model cần {} frame",
                frames_l,
                params.dim_t
            );
        }

        let plane = params.dim_f * params.dim_t;
        let mut spec = vec![0.0f32; 4 * plane];
        spec[0..plane].copy_from_slice(&re_l);
        spec[plane..2 * plane].copy_from_slice(&im_l);
        spec[2 * plane..3 * plane].copy_from_slice(&re_r);
        spec[3 * plane..4 * plane].copy_from_slice(&im_r);

        let pred = session.run(&spec, &params)?;

        let voc_l = stft.inverse(
            &pred[0..plane],
            &pred[plane..2 * plane],
            params.dim_f,
            params.dim_t,
            chunk,
        );
        let voc_r = stft.inverse(
            &pred[2 * plane..3 * plane],
            &pred[3 * plane..4 * plane],
            params.dim_f,
            params.dim_t,
            chunk,
        );

        for i in 0..chunk {
            let w = chunk_window[i];
            acc_vocals[start + i][0] += voc_l[i] * w;
            acc_vocals[start + i][1] += voc_r[i] * w;
            divider[start + i] += w;
        }

        start += gen_size;
        chunk_idx += 1;
        on_progress(chunk_idx, total_chunks);
        if chunk_idx.is_multiple_of(4) || chunk_idx == total_chunks {
            tracing::info!(
                "[Demux] MDX-Net {}/{} chunk ({:.1}s)",
                chunk_idx,
                total_chunks,
                started.elapsed().as_secs_f32()
            );
        }
    }

    let mut vocals = Vec::with_capacity(n_samples);
    let mut background = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        let idx = trim + i;
        let d = divider[idx].max(1e-8);
        let vl = acc_vocals[idx][0] / d;
        let vr = acc_vocals[idx][1] / d;
        let bl = (mix_l[idx] - vl * params.compensate) * inv_gain;
        let br = (mix_r[idx] - vr * params.compensate) * inv_gain;
        vocals.push([vl * inv_gain, vr * inv_gain]);
        background.push([bl, br]);
    }

    Ok(Stems {
        vocals: Stereo {
            sample_rate: STEM_SAMPLE_RATE,
            frames: vocals,
        },
        background: Stereo {
            sample_rate: STEM_SAMPLE_RATE,
            frames: background,
        },
        sample_rate: STEM_SAMPLE_RATE,
    })
}

struct MdxSession {
    session: Session,
}

impl MdxSession {
    fn load(path: &Path, params: &MdxParams, threads: usize) -> Result<Self> {
        if !path.exists() {
            bail!("Không tìm thấy model MDX-Net: {}", path.display());
        }
        let session = Session::builder()
            .map_err(|e| anyhow!("ort Session::builder: {e:?}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("ort optimization level: {e:?}"))?
            .with_intra_threads(threads.max(1))
            .map_err(|e| anyhow!("ort intra threads: {e:?}"))?
            .commit_from_file(path)
            .with_context(|| format!("Không nạp được ONNX '{}'", path.display()))?;
        tracing::info!(
            "[Demux] Đã nạp MDX-Net {} (dim_f={}, dim_t={}, threads={})",
            path.display(),
            params.dim_f,
            params.dim_t,
            threads
        );
        Ok(Self { session })
    }

    /// `spec` layout is `[real_L, imag_L, real_R, imag_R]` of `dim_f × dim_t` planes,
    /// matching UVR's `[1, 4, dim_f, dim_t]` MDX input (and the returned output).
    fn run(&mut self, spec: &[f32], params: &MdxParams) -> Result<Vec<f32>> {
        let plane = params.dim_f * params.dim_t;
        if spec.len() != 4 * plane {
            bail!("MDX input sai kích thước: {}", spec.len());
        }
        let tensor = Tensor::from_array((
            vec![1i64, 4, params.dim_f as i64, params.dim_t as i64],
            spec.to_vec(),
        ))
        .map_err(|e| anyhow!("ort tensor: {e:?}"))?;

        let outputs = self
            .session
            .run(inputs!["input" => tensor])
            .map_err(|e| anyhow!("MDX-Net inference thất bại: {e:?}"))?;
        let (_shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("ort extract: {e:?}"))?;
        if data.len() != 4 * plane {
            bail!(
                "MDX output sai kích thước: {} (cần {})",
                data.len(),
                4 * plane
            );
        }
        Ok(data.to_vec())
    }
}

/// UVR's STFT / iSTFT (torch semantics: center `reflect` padding, periodic Hann window).
struct Stft {
    n_fft: usize,
    hop: usize,
    window: Vec<f64>,
    forward: Arc<dyn Fft<f64>>,
    inverse: Arc<dyn Fft<f64>>,
    forward_scratch: usize,
    inverse_scratch: usize,
}

impl Stft {
    fn new(n_fft: usize, hop: usize) -> Self {
        let mut planner = FftPlanner::<f64>::new();
        let forward = planner.plan_fft_forward(n_fft);
        let inverse = planner.plan_fft_inverse(n_fft);
        let forward_scratch = forward.get_inplace_scratch_len();
        let inverse_scratch = inverse.get_inplace_scratch_len();
        let window = (0..n_fft)
            .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n_fft as f64).cos())
            .collect();
        Self {
            n_fft,
            hop,
            window,
            forward,
            inverse,
            forward_scratch,
            inverse_scratch,
        }
    }

    /// Returns `(frames, real_planes, imag_planes)` of shape `dim_f × frames`;
    /// UVR zeroes the first 3 frequency bins before the network.
    fn forward(&self, signal: &[f32], dim_f: usize) -> (usize, Vec<f32>, Vec<f32>) {
        let half = self.n_fft / 2;
        let padded = reflect_pad(signal, half);
        let frames = if padded.len() >= self.n_fft {
            (padded.len() - self.n_fft) / self.hop + 1
        } else {
            0
        };

        let mut re = vec![0.0f32; dim_f * frames];
        let mut im = vec![0.0f32; dim_f * frames];
        let mut buf = vec![Complex::new(0.0f64, 0.0); self.n_fft];
        let mut scratch = vec![Complex::new(0.0f64, 0.0); self.forward_scratch];

        for t in 0..frames {
            let base = t * self.hop;
            for k in 0..self.n_fft {
                buf[k] = Complex::new(f64::from(padded[base + k]) * self.window[k], 0.0);
            }
            self.forward.process_with_scratch(&mut buf, &mut scratch);
            for (f, bin) in buf.iter().enumerate().take(dim_f.min(buf.len())).skip(3) {
                let idx = f * frames + t;
                re[idx] = bin.re as f32;
                im[idx] = bin.im as f32;
            }
        }
        (frames, re, im)
    }

    /// Inverse STFT with zero-padded bins, synthesis window and window-envelope division,
    /// then the `n_fft / 2` center crop.
    fn inverse(
        &self,
        re: &[f32],
        im: &[f32],
        dim_f: usize,
        frames: usize,
        out_samples: usize,
    ) -> Vec<f32> {
        let half = self.n_fft / 2;
        let n_bins = half + 1;
        let total = self.n_fft + self.hop * frames.saturating_sub(1);
        let mut acc = vec![0.0f64; total];
        let mut env = vec![0.0f64; total];
        let mut buf = vec![Complex::new(0.0f64, 0.0); self.n_fft];
        let mut scratch = vec![Complex::new(0.0f64, 0.0); self.inverse_scratch];
        let scale = 1.0 / self.n_fft as f64;

        for t in 0..frames {
            for f in 0..n_bins {
                buf[f] = if f < dim_f {
                    Complex::new(f64::from(re[f * frames + t]), f64::from(im[f * frames + t]))
                } else {
                    Complex::new(0.0, 0.0)
                };
            }
            // Real-signal spectrum: DC/Nyquist are real, upper half is the conjugate mirror
            // (what torch's `irfft` reconstructs). Without this the IFFT reads stale bins.
            buf[0].im = 0.0;
            buf[half].im = 0.0;
            for f in 1..half {
                buf[self.n_fft - f] = Complex::new(buf[f].re, -buf[f].im);
            }
            self.inverse.process_with_scratch(&mut buf, &mut scratch);
            let base = t * self.hop;
            for k in 0..self.n_fft {
                acc[base + k] += buf[k].re * scale * self.window[k];
                env[base + k] += self.window[k] * self.window[k];
            }
        }

        let mut out = vec![0.0f32; out_samples];
        for (i, slot) in out.iter_mut().enumerate() {
            let idx = half + i;
            if idx < total {
                *slot = (acc[idx] / env[idx].max(1e-8)) as f32;
            }
        }
        out
    }
}

fn reflect_pad(signal: &[f32], pad: usize) -> Vec<f32> {
    let n = signal.len();
    let mut out = vec![0.0f32; n + 2 * pad];
    if n == 0 {
        return out;
    }
    for i in 0..pad {
        let left = pad.saturating_sub(i).min(n - 1);
        out[i] = signal[left];
        let right = if n >= i + 2 { n - 2 - i } else { 0 };
        out[n + pad + i] = signal[right];
    }
    out[pad..pad + n].copy_from_slice(signal);
    out
}

fn symmetric_hann(len: usize) -> Vec<f32> {
    if len <= 1 {
        return vec![1.0; len];
    }
    (0..len)
        .map(|i| {
            (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (len - 1) as f64).cos()) as f32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stft_frame_count_matches_mdx_chunk() {
        let stft = Stft::new(7680, 1024);
        let chunk = 1024 * 255;
        let signal = vec![0.1f32; chunk];
        let (frames, re, im) = stft.forward(&signal, 3072);
        assert_eq!(frames, 256);
        assert_eq!(re.len(), 3072 * 256);
        assert_eq!(im.len(), 3072 * 256);
        // UVR zeroes the first 3 frequency bins.
        for f in 0..3 {
            assert!(re[f * frames + 1].abs() < 1e-9);
        }
    }

    #[test]
    fn test_istft_length_equals_chunk() {
        let stft = Stft::new(7680, 1024);
        let chunk = 1024 * 255;
        let frames = 256;
        let re = vec![0.0f32; 3072 * frames];
        let im = vec![0.0f32; 3072 * frames];
        let out = stft.inverse(&re, &im, 3072, frames, chunk);
        assert_eq!(out.len(), chunk);
        assert!(out.iter().all(|s| s.is_finite()));
    }
}
