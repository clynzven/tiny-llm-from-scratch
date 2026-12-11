//! Lesson 10: self-attention. Every character asks a question (query), every earlier character offers a label (key)
//! and some content (value). The best matches are blended into a new, context-aware vector.

use crate::{
    autograd::{Tape, Var},
    lm::LanguageModel,
    optim::Adam,
    rng::Rng,
    tensor::{ShapeError, Tensor},
};

/// One head of causal self-attention over `x` (rows = positions). Returns the blended output and the weights.
pub fn causal_attention(
    t: &mut Tape,
    x: Var,
    wq: Var,
    wk: Var,
    wv: Var,
) -> Result<(Var, Var), ShapeError> {
    let dim = t.value(wq).cols;
    let q = t.matmul(x, wq)?;
    let k = t.matmul(x, wk)?;
    let v = t.matmul(x, wv)?;
    let scores = t.matmul_t(q, k)?;
    // Dividing by sqrt(dim) keeps the scores from growing with the vector size, which would make softmax too sharp.
    let scores = t.scale(scores, 1.0 / (dim as f32).sqrt());
    let weights = t.softmax_causal(scores)?;
    let out = t.matmul(weights, v)?;
    Ok((out, weights))
}

/// tok, pos, wq, wk, wv, wo, w_out, b_out
pub const PARAM_NAMES: [&str; 8] = ["tok", "pos", "wq", "wk", "wv", "wo", "w_out", "b_out"];

/// Forward pass for one sequence. Returns the logits (one row per position) and the attention weights.
pub fn forward_seq(t: &mut Tape, p: &[Var], ids: &[usize]) -> Result<(Var, Var), ShapeError> {
    let positions: Vec<usize> = (0..ids.len()).collect();
    let tok = t.gather(p[0], ids)?;
    let pos = t.gather(p[1], &positions)?;
    let x = t.add(tok, pos)?;
    let (attended, weights) = causal_attention(t, x, p[2], p[3], p[4])?;
    let projected = t.matmul(attended, p[5])?;
    // Residual connection: keep the original information and add what attention found.
    let h = t.add(x, projected)?;
    let logits = t.matmul(h, p[6])?;
    Ok((t.add_bias(logits, p[7])?, weights))
}

#[derive(Debug, Clone)]
pub struct AttnLm {
    pub vocab: usize,
    pub ctx: usize,
    pub dim: usize,
    pub params: Vec<Tensor>,
}

impl AttnLm {
    pub fn new(vocab: usize, ctx: usize, dim: usize, rng: &mut Rng) -> Self {
        let s = (1.0 / dim as f32).sqrt();
        let params = vec![
            Tensor::randn(vocab, dim, 0.1, rng),
            Tensor::randn(ctx, dim, 0.1, rng),
            Tensor::randn(dim, dim, s, rng),
            Tensor::randn(dim, dim, s, rng),
            Tensor::randn(dim, dim, s, rng),
            Tensor::randn(dim, dim, s, rng),
            Tensor::randn(dim, vocab, s, rng),
            Tensor::zeros(1, vocab),
        ];
        Self {
            vocab,
            ctx,
            dim,
            params,
        }
    }

    pub fn param_count(&self) -> usize {
        self.params.iter().map(|p| p.data.len()).sum()
    }

    /// Trains on random windows. Each window predicts the next character at every position, so one window teaches
    /// `ctx` examples at once. `batch` windows share one tape and one Adam step.
    pub fn train(
        &mut self,
        ids: &[usize],
        steps: usize,
        batch: usize,
        lr: f32,
        rng: &mut Rng,
        mut report: impl FnMut(usize, f32),
    ) -> Result<(), ShapeError> {
        if ids.len() <= self.ctx + 1 {
            return Err(ShapeError("training text is too short".into()));
        }
        let mut adam = Adam::new(&self.params, lr);
        let starts = ids.len() - self.ctx - 1;
        for step in 0..steps {
            let mut tape = Tape::new();
            let vars: Vec<Var> = self.params.iter().map(|p| tape.leaf(p.clone())).collect();
            let mut total: Option<Var> = None;
            for _ in 0..batch {
                let i = rng.below(starts);
                let (logits, _) = forward_seq(&mut tape, &vars, &ids[i..i + self.ctx])?;
                let loss = tape.cross_entropy(logits, &ids[i + 1..i + self.ctx + 1])?;
                total = Some(match total {
                    Some(sum) => tape.add(sum, loss)?,
                    None => loss,
                });
            }
            let total = total.ok_or_else(|| ShapeError("batch must be at least 1".into()))?;
            let loss = tape.scale(total, 1.0 / batch as f32);
            tape.backward(loss)?;
            report(step, tape.value(loss).data[0]);
            let grads: Vec<&Tensor> = vars.iter().map(|&v| tape.grad(v)).collect();
            adam.step(&mut self.params, &grads)?;
        }
        Ok(())
    }

    /// The attention weights (one row per position) the model uses on `ids`.
    pub fn attention_map(&self, ids: &[usize]) -> Result<Tensor, ShapeError> {
        if ids.is_empty() || ids.len() > self.ctx {
            return Err(ShapeError(format!("need 1 to {} ids", self.ctx)));
        }
        let mut tape = Tape::new();
        let vars: Vec<Var> = self.params.iter().map(|p| tape.leaf(p.clone())).collect();
        let (_, weights) = forward_seq(&mut tape, &vars, ids)?;
        Ok(tape.value(weights).clone())
    }
}

impl LanguageModel for AttnLm {
    fn context_len(&self) -> usize {
        self.ctx
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn next_probs(&self, context: &[usize]) -> Result<Vec<f32>, ShapeError> {
        if context.is_empty() || context.len() > self.ctx {
            return Err(ShapeError(format!("need 1 to {} ids of context", self.ctx)));
        }
        let mut tape = Tape::new();
        let vars: Vec<Var> = self.params.iter().map(|p| tape.leaf(p.clone())).collect();
        let (logits, _) = forward_seq(&mut tape, &vars, context)?;
        let row = tape.value(logits).row(context.len() - 1);
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = row.iter().map(|x| (x - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        Ok(exps.iter().map(|e| e / sum).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{autograd::max_grad_error, lm::eval_loss};

    fn scaled_model(seed: u64) -> AttnLm {
        let mut rng = Rng::new(seed);
        let mut m = AttnLm::new(5, 4, 6, &mut rng);
        for p in m.params.iter_mut() {
            p.data.iter_mut().for_each(|v| *v *= 3.0);
        }
        m
    }

    #[test]
    fn attention_rows_sum_to_one_and_never_look_ahead() {
        let m = scaled_model(1);
        let w = m.attention_map(&[0, 1, 2, 3]).unwrap();
        for r in 0..4 {
            assert!((w.row(r).iter().sum::<f32>() - 1.0).abs() < 1e-5);
            for c in r + 1..4 {
                assert_eq!(
                    w.get(r, c),
                    0.0,
                    "position {r} looks at the future position {c}"
                );
            }
        }
    }

    #[test]
    fn changing_a_later_character_does_not_change_earlier_predictions() {
        let m = scaled_model(2);
        let mut tape = Tape::new();
        let vars: Vec<Var> = m.params.iter().map(|p| tape.leaf(p.clone())).collect();
        let (a, _) = forward_seq(&mut tape, &vars, &[1, 2, 3, 4]).unwrap();
        let (b, _) = forward_seq(&mut tape, &vars, &[1, 2, 3, 0]).unwrap();
        for r in 0..3 {
            assert_eq!(tape.value(a).row(r), tape.value(b).row(r));
        }
        assert_ne!(tape.value(a).row(3), tape.value(b).row(3));
    }

    #[test]
    fn gradient_check_through_attention() {
        let m = scaled_model(3);
        let err = max_grad_error(&m.params, |t, p| {
            let (logits, _) = forward_seq(t, p, &[0, 3, 1, 4])?;
            t.cross_entropy(logits, &[3, 1, 4, 2])
        })
        .unwrap();
        assert!(err < 3e-2, "worst relative error {err}");
    }

    #[test]
    fn learns_to_copy_the_previous_pair() {
        let ids: Vec<usize> = (0..600).map(|i| (i / 2) % 3).collect();
        let mut rng = Rng::new(4);
        let mut m = AttnLm::new(3, 6, 8, &mut rng);
        let before = eval_loss(&m, &ids, 60).unwrap();
        m.train(&ids, 200, 4, 0.02, &mut rng, |_, _| {}).unwrap();
        let after = eval_loss(&m, &ids, 60).unwrap();
        assert!(after < before * 0.5, "loss went {before} -> {after}");
    }

    #[test]
    fn bad_context_is_an_error() {
        let m = scaled_model(5);
        assert!(m.next_probs(&[]).is_err());
        assert!(m.next_probs(&[0; 5]).is_err());
        assert!(m.attention_map(&[]).is_err());
    }
}
