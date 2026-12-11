//! A language model is anything that turns the last few characters into probabilities for the next one.
//! Lessons 9 to 12 each plug a stronger model into this same shape.

use crate::{rng::Rng, tensor::ShapeError};

pub trait LanguageModel {
    /// How many characters of history the model can look at.
    fn context_len(&self) -> usize;
    fn vocab_size(&self) -> usize;
    /// Probabilities for the next character after `context` (at most `context_len()` ids, oldest first).
    fn next_probs(&self, context: &[usize]) -> Result<Vec<f32>, ShapeError>;
}

/// Average negative log-likelihood over up to `max_windows` evenly spaced windows of `ids`.
pub fn eval_loss<M: LanguageModel>(
    model: &M,
    ids: &[usize],
    max_windows: usize,
) -> Result<f32, ShapeError> {
    let ctx = model.context_len();
    if ids.len() <= ctx || max_windows == 0 {
        return Err(ShapeError("not enough text to evaluate".into()));
    }
    let total = ids.len() - ctx;
    let stride = (total / max_windows).max(1);
    let (mut sum, mut n) = (0.0f32, 0usize);
    let mut i = 0;
    while i < total && n < max_windows {
        let p = model.next_probs(&ids[i..i + ctx])?;
        sum -= p[ids[i + ctx]].max(1e-9).ln();
        n += 1;
        i += stride;
    }
    Ok(sum / n as f32)
}

/// Writes `length` new characters after `prompt`, sampling with `temperature` (1.0 = as the model sees it).
pub fn generate_text<M: LanguageModel>(
    model: &M,
    prompt: &[usize],
    length: usize,
    temperature: f32,
    rng: &mut Rng,
) -> Result<Vec<usize>, ShapeError> {
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err(ShapeError("temperature must be a number above zero".into()));
    }
    let mut out = prompt.to_vec();
    for _ in 0..length {
        let start = out.len().saturating_sub(model.context_len());
        let probs = model.next_probs(&out[start..])?;
        let chosen = sample_from(&probs, temperature, rng);
        out.push(chosen);
    }
    Ok(out)
}

/// Picks one id from `probs`, after sharpening (T below 1) or flattening (T above 1) them: p^(1/T), renormalized.
pub fn sample_from(probs: &[f32], temperature: f32, rng: &mut Rng) -> usize {
    let weights: Vec<f32> = probs
        .iter()
        .map(|p| p.max(1e-12).powf(1.0 / temperature))
        .collect();
    let total: f32 = weights.iter().sum();
    let mut pick = rng.next_f32() * total;
    for (i, w) in weights.iter().enumerate() {
        if pick < *w {
            return i;
        }
        pick -= w;
    }
    weights.len() - 1
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Uniform;

    impl LanguageModel for Uniform {
        fn context_len(&self) -> usize {
            4
        }
        fn vocab_size(&self) -> usize {
            3
        }
        fn next_probs(&self, _context: &[usize]) -> Result<Vec<f32>, ShapeError> {
            Ok(vec![1.0 / 3.0; 3])
        }
    }

    #[test]
    fn bad_temperatures_are_errors() {
        for t in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(
                generate_text(&Uniform, &[0], 5, t, &mut Rng::new(1)).is_err(),
                "temperature {t}"
            );
        }
    }

    #[test]
    fn generation_returns_the_prompt_plus_new_ids() {
        let out = generate_text(&Uniform, &[1, 2], 10, 1.0, &mut Rng::new(1)).unwrap();
        assert_eq!(out.len(), 12);
        assert_eq!(&out[..2], &[1, 2]);
        assert!(out.iter().all(|&i| i < 3));
    }

    #[test]
    fn eval_loss_of_a_uniform_model_is_ln_three() {
        let ids: Vec<usize> = (0..50).map(|i| i % 3).collect();
        let loss = eval_loss(&Uniform, &ids, 20).unwrap();
        assert!((loss - 3f32.ln()).abs() < 1e-4);
        assert!(eval_loss(&Uniform, &ids[..3], 5).is_err());
    }

    #[test]
    fn sample_from_respects_the_weights() {
        let mut rng = Rng::new(3);
        let picks: Vec<usize> = (0..200)
            .map(|_| sample_from(&[0.0, 1.0, 0.0], 1.0, &mut rng))
            .collect();
        assert!(picks.iter().all(|&p| p == 1));
    }
}
