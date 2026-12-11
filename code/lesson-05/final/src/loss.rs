//! Lesson 4: how wrong is the model? Average surprise on the text it is asked to predict.

use crate::sampling::NextToken;

/// Splits ids into a training part and a held-out part the model never sees while learning.
pub fn split(ids: &[usize], train_share: f32) -> (&[usize], &[usize]) {
    let cut = ((ids.len() as f32) * train_share.clamp(0.0, 1.0)) as usize;
    ids.split_at(cut)
}

/// Mean negative log probability of each next id (lower is better). Needs at least two ids.
pub fn average_loss<M: NextToken>(model: &M, ids: &[usize]) -> Result<f32, String> {
    if ids.len() < 2 {
        return Err("need at least two ids to measure loss".to_string());
    }
    let mut total = 0.0f32;
    for pair in ids.windows(2) {
        let p = model.probs(pair[0])[pair[1]];
        total -= p.max(1e-12).ln();
    }
    Ok(total / (ids.len() - 1) as f32)
}

/// Perplexity: "the model is as unsure as if it chose between this many equally likely options".
pub fn perplexity(loss: f32) -> f32 {
    loss.exp()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bigram::Bigram;

    struct Uniform(usize);
    impl NextToken for Uniform {
        fn vocab_size(&self) -> usize {
            self.0
        }
        fn probs(&self, _prev: usize) -> Vec<f32> {
            vec![1.0 / self.0 as f32; self.0]
        }
    }

    #[test]
    fn a_clueless_model_scores_ln_of_vocab_size() {
        let loss = average_loss(&Uniform(10), &[0, 1, 2, 3, 4]).unwrap();
        assert!((loss - 10f32.ln()).abs() < 1e-5);
        assert!((perplexity(loss) - 10.0).abs() < 1e-3);
    }

    #[test]
    fn counting_beats_guessing() {
        let ids: Vec<usize> = (0..200).map(|i| i % 3).collect(); // 0 1 2 0 1 2 ...
        let mut m = Bigram::new(3);
        m.fit(&ids);
        assert!(average_loss(&m, &ids).unwrap() < average_loss(&Uniform(3), &ids).unwrap());
    }

    #[test]
    fn too_short_input_is_an_error() {
        assert!(average_loss(&Uniform(3), &[1]).is_err());
    }

    #[test]
    fn split_keeps_every_id() {
        let ids = [1, 2, 3, 4, 5];
        let (a, b) = split(&ids, 0.8);
        assert_eq!((a.len(), b.len()), (4, 1));
    }
}
