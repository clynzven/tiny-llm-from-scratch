//! Lesson 9: a neural network that looks at several characters at once.
//! characters -> embedding rows -> one long row -> hidden layer (ReLU) -> scores for every next character.

use crate::{
    autograd::{Tape, Var},
    lm::LanguageModel,
    optim::Adam,
    rng::Rng,
    tensor::{ShapeError, Tensor},
};

/// The id used to fill the history before the text starts (the newline character).
const PAD: usize = 0;

#[derive(Debug, Clone)]
pub struct Mlp {
    pub vocab: usize,
    pub ctx: usize,
    pub dim: usize,
    pub hidden: usize,
    /// emb, w1, b1, w2, b2
    pub params: Vec<Tensor>,
}

/// The forward pass, written once and used for training, evaluation and the gradient check.
/// `windows` holds `ctx` ids per example, flattened.
pub fn forward(t: &mut Tape, p: &[Var], windows: &[usize], ctx: usize) -> Result<Var, ShapeError> {
    let n = windows.len() / ctx;
    let dim = t.value(p[0]).cols;
    let e = t.gather(p[0], windows)?;
    let x = t.reshape(e, n, ctx * dim)?;
    let h = t.matmul(x, p[1])?;
    let h = t.add_bias(h, p[2])?;
    let h = t.relu(h);
    let o = t.matmul(h, p[3])?;
    t.add_bias(o, p[4])
}

impl Mlp {
    pub fn new(vocab: usize, ctx: usize, dim: usize, hidden: usize, rng: &mut Rng) -> Self {
        let params = vec![
            Tensor::randn(vocab, dim, 0.1, rng),
            Tensor::randn(ctx * dim, hidden, (2.0 / (ctx * dim) as f32).sqrt(), rng),
            Tensor::zeros(1, hidden),
            Tensor::randn(hidden, vocab, (1.0 / hidden as f32).sqrt(), rng),
            Tensor::zeros(1, vocab),
        ];
        Self {
            vocab,
            ctx,
            dim,
            hidden,
            params,
        }
    }

    pub fn param_count(&self) -> usize {
        self.params.iter().map(|p| p.data.len()).sum()
    }

    /// Trains with Adam on random windows of `ids`. `report` gets (step, loss) every step.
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
        let starts = ids.len() - self.ctx;
        for step in 0..steps {
            let mut windows = Vec::with_capacity(batch * self.ctx);
            let mut targets = Vec::with_capacity(batch);
            for _ in 0..batch {
                let i = rng.below(starts);
                windows.extend_from_slice(&ids[i..i + self.ctx]);
                targets.push(ids[i + self.ctx]);
            }
            let mut tape = Tape::new();
            let vars: Vec<Var> = self.params.iter().map(|p| tape.leaf(p.clone())).collect();
            let logits = forward(&mut tape, &vars, &windows, self.ctx)?;
            let loss = tape.cross_entropy(logits, &targets)?;
            tape.backward(loss)?;
            report(step, tape.value(loss).data[0]);
            let grads: Vec<&Tensor> = vars.iter().map(|&v| tape.grad(v)).collect();
            adam.step(&mut self.params, &grads)?;
        }
        Ok(())
    }
}

impl LanguageModel for Mlp {
    fn context_len(&self) -> usize {
        self.ctx
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn next_probs(&self, context: &[usize]) -> Result<Vec<f32>, ShapeError> {
        if context.len() > self.ctx {
            return Err(ShapeError(format!(
                "context of {} is longer than {}",
                context.len(),
                self.ctx
            )));
        }
        let mut window = vec![PAD; self.ctx - context.len()];
        window.extend_from_slice(context);
        let mut tape = Tape::new();
        let vars: Vec<Var> = self.params.iter().map(|p| tape.leaf(p.clone())).collect();
        let logits = forward(&mut tape, &vars, &window, self.ctx)?;
        let row = tape.value(logits).row(0);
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

    #[test]
    fn gradient_check_on_the_real_forward_pass() {
        let mut rng = Rng::new(8);
        let mut m = Mlp::new(6, 3, 4, 7, &mut rng);
        // Larger numbers than at the start of training: gradients then stand clear of f32 rounding noise.
        for p in m.params.iter_mut() {
            p.data.iter_mut().for_each(|v| *v *= 6.0);
        }
        for k in [2, 4] {
            m.params[k]
                .data
                .iter_mut()
                .for_each(|v| *v = rng.next_normal() * 0.5);
        }
        let windows = [0, 1, 2, 3, 4, 5, 2, 2, 1];
        let err = max_grad_error(&m.params, |t, p| {
            let logits = forward(t, p, &windows, 3)?;
            t.cross_entropy(logits, &[4, 0, 3])
        })
        .unwrap();
        assert!(err < 3e-2, "worst relative error {err}");
    }

    #[test]
    fn learns_a_repeating_pattern() {
        let ids: Vec<usize> = (0..400).map(|i| i % 4).collect();
        let mut rng = Rng::new(1);
        let mut m = Mlp::new(4, 3, 4, 16, &mut rng);
        let before = eval_loss(&m, &ids, 100).unwrap();
        m.train(&ids, 300, 32, 0.02, &mut rng, |_, _| {}).unwrap();
        let after = eval_loss(&m, &ids, 100).unwrap();
        assert!(after < before * 0.2, "loss went {before} -> {after}");
    }

    #[test]
    fn probabilities_sum_to_one_and_short_context_is_padded() {
        let mut rng = Rng::new(2);
        let m = Mlp::new(5, 4, 3, 8, &mut rng);
        let p = m.next_probs(&[1, 2]).unwrap();
        assert_eq!(p.len(), 5);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(m.next_probs(&[0; 5]).is_err());
    }
}
