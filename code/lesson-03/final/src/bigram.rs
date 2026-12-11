//! Lesson 2: the simplest language model. Count which character follows which.

/// How often each character follows each other character.
#[derive(Debug, Clone)]
pub struct Bigram {
    vocab_size: usize,
    counts: Vec<u32>, // row = previous id, column = next id
}

impl Bigram {
    /// An empty model for `vocab_size` symbols.
    pub fn new(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            counts: vec![0; vocab_size * vocab_size],
        }
    }

    /// Counts every neighbouring pair in `ids`.
    pub fn fit(&mut self, ids: &[usize]) {
        for pair in ids.windows(2) {
            self.counts[pair[0] * self.vocab_size + pair[1]] += 1;
        }
    }

    /// Probability of each next id after `prev`. Add-one smoothing keeps every probability above zero.
    pub fn probs(&self, prev: usize) -> Vec<f32> {
        let row = &self.counts[prev * self.vocab_size..(prev + 1) * self.vocab_size];
        let total: u32 = row.iter().sum();
        let denom = (total as usize + self.vocab_size) as f32;
        row.iter().map(|&c| (c as f32 + 1.0) / denom).collect()
    }

    /// The single most likely next id (ties go to the lowest id).
    pub fn most_likely(&self, prev: usize) -> usize {
        let p = self.probs(prev);
        let mut best = 0;
        for (i, &x) in p.iter().enumerate() {
            if x > p[best] {
                best = i;
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_the_pairs() {
        let mut m = Bigram::new(2);
        m.fit(&[0, 1, 0, 1, 0, 0]); // 0->1 twice, 1->0 twice, 0->0 once
        let p = m.probs(0); // row 0: counts [1, 2] -> smoothed [2/5, 3/5]
        assert!((p[0] - 0.4).abs() < 1e-6);
        assert!((p[1] - 0.6).abs() < 1e-6);
        assert_eq!(m.most_likely(0), 1);
    }

    #[test]
    fn probabilities_sum_to_one() {
        let mut m = Bigram::new(3);
        m.fit(&[0, 1, 2, 1, 0]);
        for prev in 0..3 {
            let s: f32 = m.probs(prev).iter().sum();
            assert!((s - 1.0).abs() < 1e-5);
        }
    }
}
