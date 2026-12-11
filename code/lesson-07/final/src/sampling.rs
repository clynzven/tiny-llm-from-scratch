//! Lesson 3: instead of always taking the top character, roll weighted dice.

use crate::rng::Rng;

/// Anything that can say how likely each next id is after `prev`.
pub trait NextToken {
    /// Number of symbols the model knows.
    fn vocab_size(&self) -> usize;
    /// Probability of every possible next id after `prev`.
    fn probs(&self, prev: usize) -> Vec<f32>;
}

impl NextToken for crate::bigram::Bigram {
    fn vocab_size(&self) -> usize {
        self.probs(0).len()
    }
    fn probs(&self, prev: usize) -> Vec<f32> {
        crate::bigram::Bigram::probs(self, prev)
    }
}

/// Reshapes a probability list with a temperature: below 1 is bolder, above 1 is wilder.
pub fn with_temperature(probs: &[f32], temperature: f32) -> Result<Vec<f32>, String> {
    if temperature.is_nan() || temperature <= 0.0 {
        return Err(format!("temperature must be positive, got {temperature}"));
    }
    let logits: Vec<f32> = probs
        .iter()
        .map(|&p| p.max(1e-12).ln() / temperature)
        .collect();
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&l| (l - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    Ok(exps.iter().map(|&e| e / sum).collect())
}

/// Picks an index with chance proportional to its probability.
pub fn sample(probs: &[f32], rng: &mut Rng) -> usize {
    let mut roll = rng.next_f32();
    for (i, &p) in probs.iter().enumerate() {
        if roll < p {
            return i;
        }
        roll -= p;
    }
    probs.len() - 1 // rounding left a sliver: use the last id
}

/// Writes `len` ids after `start`.
pub fn generate<M: NextToken>(
    model: &M,
    start: usize,
    len: usize,
    temperature: f32,
    rng: &mut Rng,
) -> Result<Vec<usize>, String> {
    let mut out = vec![start];
    for _ in 0..len {
        let prev = *out.last().unwrap_or(&start);
        let p = with_temperature(&model.probs(prev), temperature)?;
        out.push(sample(&p, rng));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_temperature_sharpens_and_high_flattens() {
        let p = [0.7, 0.2, 0.1];
        let cold = with_temperature(&p, 0.3).unwrap();
        let hot = with_temperature(&p, 3.0).unwrap();
        assert!(cold[0] > p[0]);
        assert!(hot[0] < p[0]);
        assert!((cold.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn bad_temperature_is_an_error() {
        assert!(with_temperature(&[0.5, 0.5], 0.0).is_err());
        assert!(with_temperature(&[0.5, 0.5], f32::NAN).is_err());
    }

    #[test]
    fn sampling_follows_the_probabilities() {
        let mut rng = Rng::new(1);
        let p = [0.8, 0.2];
        let n = 20_000;
        let zeros = (0..n).filter(|_| sample(&p, &mut rng) == 0).count();
        let share = zeros as f32 / n as f32;
        assert!((share - 0.8).abs() < 0.02, "share was {share}");
    }
}
