//! Lesson 5: instead of counting, learn the table by nudging it to be less wrong.

use crate::{rng::Rng, sampling::NextToken};

/// A bigram model whose numbers (logits) are learned with gradient descent.
#[derive(Debug, Clone)]
pub struct BigramSgd {
    vocab_size: usize,
    /// Row = previous id, column = score for the next id. Start at zero: every id equally likely.
    pub logits: Vec<f32>,
}

impl BigramSgd {
    /// A fresh, untrained model.
    pub fn new(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            logits: vec![0.0; vocab_size * vocab_size],
        }
    }

    /// Rebuilds a model from saved numbers. The table must be `vocab_size * vocab_size` finite values.
    pub fn from_logits(vocab_size: usize, logits: Vec<f32>) -> Result<Self, String> {
        if logits.len() != vocab_size * vocab_size {
            return Err(format!(
                "expected {} logits, got {}",
                vocab_size * vocab_size,
                logits.len()
            ));
        }
        if logits.iter().any(|x| !x.is_finite()) {
            return Err("logits contain a NaN or infinite value".to_string());
        }
        Ok(Self { vocab_size, logits })
    }

    fn row_probs(&self, prev: usize) -> Vec<f32> {
        let row = &self.logits[prev * self.vocab_size..(prev + 1) * self.vocab_size];
        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = row.iter().map(|&l| (l - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        exps.iter().map(|&e| e / sum).collect()
    }

    /// Average loss on `pairs` and the gradient of that loss for every logit.
    /// For softmax + cross entropy the gradient of a row is simply `probs - one_hot(target)`.
    pub fn gradient(&self, pairs: &[(usize, usize)]) -> (f32, Vec<f32>) {
        let mut grad = vec![0.0f32; self.logits.len()];
        let mut loss = 0.0f32;
        for &(prev, next) in pairs {
            let p = self.row_probs(prev);
            loss -= p[next].max(1e-12).ln();
            for (j, &pj) in p.iter().enumerate() {
                let target = if j == next { 1.0 } else { 0.0 };
                grad[prev * self.vocab_size + j] += pj - target;
            }
        }
        let n = pairs.len().max(1) as f32;
        grad.iter_mut().for_each(|g| *g /= n);
        (loss / n, grad)
    }

    /// One nudge: move every logit a little against its gradient. Returns the loss before the move.
    pub fn step(&mut self, pairs: &[(usize, usize)], learning_rate: f32) -> f32 {
        let (loss, grad) = self.gradient(pairs);
        for (w, g) in self.logits.iter_mut().zip(&grad) {
            *w -= learning_rate * g;
        }
        loss
    }

    /// Trains on random batches of neighbouring pairs from `ids`. `on_step(step, loss)` lets callers print progress.
    pub fn train(
        &mut self,
        ids: &[usize],
        steps: usize,
        batch: usize,
        learning_rate: f32,
        rng: &mut Rng,
        mut on_step: impl FnMut(usize, f32),
    ) {
        if ids.len() < 2 {
            return;
        }
        for s in 0..steps {
            let pairs: Vec<(usize, usize)> = (0..batch)
                .map(|_| {
                    let i = rng.below(ids.len() - 1);
                    (ids[i], ids[i + 1])
                })
                .collect();
            let loss = self.step(&pairs, learning_rate);
            on_step(s, loss);
        }
    }
}

impl NextToken for BigramSgd {
    fn vocab_size(&self) -> usize {
        self.vocab_size
    }
    fn probs(&self, prev: usize) -> Vec<f32> {
        self.row_probs(prev)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loss::average_loss;

    #[test]
    fn gradient_matches_finite_differences() {
        let mut m = BigramSgd::new(3);
        m.logits = vec![0.1, -0.2, 0.3, 0.0, 0.5, -0.1, 0.2, 0.2, -0.4];
        let pairs = [(0, 1), (0, 2), (1, 1), (2, 0)];
        let (_, grad) = m.gradient(&pairs);
        let eps = 1e-3;
        for (k, analytic) in grad.iter().enumerate() {
            let mut hi = m.clone();
            hi.logits[k] += eps;
            let mut lo = m.clone();
            lo.logits[k] -= eps;
            let numeric = (hi.gradient(&pairs).0 - lo.gradient(&pairs).0) / (2.0 * eps);
            assert!(
                (numeric - analytic).abs() < 1e-3,
                "logit {k}: numeric {numeric}, analytic {analytic}"
            );
        }
    }

    #[test]
    fn learning_lowers_the_loss() {
        let ids: Vec<usize> = (0..300).map(|i| i % 3).collect();
        let mut m = BigramSgd::new(3);
        let before = average_loss(&m, &ids).unwrap();
        m.train(&ids, 300, 32, 1.0, &mut Rng::new(3), |_, _| {});
        let after = average_loss(&m, &ids).unwrap();
        assert!(after < before * 0.2, "before {before}, after {after}");
    }
}
