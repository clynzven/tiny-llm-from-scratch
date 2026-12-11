//! Lesson 3: instead of always taking the top character, roll weighted dice.
#![allow(unused_variables)]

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
    todo!("lesson 3: write `with_temperature`; the tests in this file show what it must do")
}

/// Picks an index with chance proportional to its probability.
pub fn sample(probs: &[f32], rng: &mut Rng) -> usize {
    todo!("lesson 3: write `sample`; the tests in this file show what it must do")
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
