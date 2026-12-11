//! Lesson 11: the transformer block and a tiny GPT.
//! tokens + positions -> [ layer norm -> multi-head attention -> add ] -> [ layer norm -> MLP -> add ] (x layers)
//! -> final layer norm -> scores for the next character (using the embedding table again, "weight tying").

use crate::{
    autograd::{Tape, Var},
    lm::LanguageModel,
    optim::Adam,
    rng::Rng,
    tensor::{ShapeError, Tensor},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub vocab: usize,
    pub ctx: usize,
    pub dim: usize,
    pub heads: usize,
    pub layers: usize,
}

impl Config {
    pub fn validate(&self) -> Result<(), ShapeError> {
        if self.vocab == 0 || self.ctx == 0 || self.dim == 0 || self.heads == 0 || self.layers == 0
        {
            return Err(ShapeError(
                "every size in the config must be above zero".into(),
            ));
        }
        if !self.dim.is_multiple_of(self.heads) {
            return Err(ShapeError(format!(
                "dim {} must divide evenly into {} heads",
                self.dim, self.heads
            )));
        }
        Ok(())
    }
}

/// Parameters per layer: ln1 gain/bias, wq, wk, wv, wo, ln2 gain/bias, fc1 weight/bias, fc2 weight/bias.
const PER_LAYER: usize = 12;
/// Before the layers: token table and position table.
const HEAD: usize = 2;

/// The shape of every parameter, in order. Used to build, check and load models.
pub fn shapes(c: &Config) -> Vec<(usize, usize)> {
    let d = c.dim;
    let mut out = vec![(c.vocab, d), (c.ctx, d)];
    for _ in 0..c.layers {
        out.extend([
            (1, d),
            (1, d),
            (d, d),
            (d, d),
            (d, d),
            (d, d),
            (1, d),
            (1, d),
            (d, 4 * d),
            (1, 4 * d),
            (4 * d, d),
            (1, d),
        ]);
    }
    out.extend([(1, d), (1, d)]);
    out
}

/// The forward pass for one sequence. Returns one row of scores per position.
pub fn forward_seq(t: &mut Tape, c: &Config, p: &[Var], ids: &[usize]) -> Result<Var, ShapeError> {
    if p.len() != HEAD + PER_LAYER * c.layers + 2 {
        return Err(ShapeError(format!(
            "expected {} parameters, got {}",
            HEAD + PER_LAYER * c.layers + 2,
            p.len()
        )));
    }
    let positions: Vec<usize> = (0..ids.len()).collect();
    let tok = t.gather(p[0], ids)?;
    let pos = t.gather(p[1], &positions)?;
    let mut x = t.add(tok, pos)?;
    let hd = c.dim / c.heads;
    for l in 0..c.layers {
        let b = &p[HEAD + PER_LAYER * l..HEAD + PER_LAYER * (l + 1)];
        // Attention sub-layer.
        let h = t.layer_norm(x, b[0], b[1])?;
        let q = t.matmul(h, b[2])?;
        let k = t.matmul(h, b[3])?;
        let v = t.matmul(h, b[4])?;
        let mut heads = Vec::with_capacity(c.heads);
        for i in 0..c.heads {
            let (qh, kh, vh) = (
                t.slice_cols(q, i * hd, hd)?,
                t.slice_cols(k, i * hd, hd)?,
                t.slice_cols(v, i * hd, hd)?,
            );
            let scores = t.matmul_t(qh, kh)?;
            let scores = t.scale(scores, 1.0 / (hd as f32).sqrt());
            let w = t.softmax_causal(scores)?;
            heads.push(t.matmul(w, vh)?);
        }
        let merged = t.concat_cols(&heads)?;
        let attended = t.matmul(merged, b[5])?;
        x = t.add(x, attended)?;
        // MLP sub-layer.
        let h = t.layer_norm(x, b[6], b[7])?;
        let h = t.matmul(h, b[8])?;
        let h = t.add_bias(h, b[9])?;
        let h = t.gelu(h);
        let h = t.matmul(h, b[10])?;
        let h = t.add_bias(h, b[11])?;
        x = t.add(x, h)?;
    }
    let n = p.len();
    let x = t.layer_norm(x, p[n - 2], p[n - 1])?;
    t.matmul_t(x, p[0])
}

#[derive(Debug, Clone)]
pub struct Gpt {
    pub config: Config,
    pub params: Vec<Tensor>,
}

impl Gpt {
    pub fn new(config: Config, rng: &mut Rng) -> Result<Self, ShapeError> {
        config.validate()?;
        let params = shapes(&config)
            .into_iter()
            .enumerate()
            .map(|(i, (r, c))| {
                let is_gain = r == 1 && c == config.dim && Self::is_norm_gain(&config, i);
                if is_gain {
                    Tensor::from_vec(1, c, vec![1.0; c])
                } else if r == 1 {
                    Ok(Tensor::zeros(r, c))
                } else {
                    Ok(Tensor::randn(r, c, 0.08, rng))
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { config, params })
    }

    fn is_norm_gain(c: &Config, index: usize) -> bool {
        let last = HEAD + PER_LAYER * c.layers;
        if index == last {
            return true;
        }
        index >= HEAD && index < last && matches!((index - HEAD) % PER_LAYER, 0 | 6)
    }

    /// Rebuilds a model from saved tensors, checking every shape.
    pub fn from_params(config: Config, params: Vec<Tensor>) -> Result<Self, ShapeError> {
        config.validate()?;
        let expected = shapes(&config);
        if params.len() != expected.len() {
            return Err(ShapeError(format!(
                "expected {} tensors, got {}",
                expected.len(),
                params.len()
            )));
        }
        for (i, (p, (r, c))) in params.iter().zip(expected).enumerate() {
            if (p.rows, p.cols) != (r, c) {
                return Err(ShapeError(format!(
                    "tensor {i} is {}x{}, expected {r}x{c}",
                    p.rows, p.cols
                )));
            }
            if p.data.iter().any(|x| !x.is_finite()) {
                return Err(ShapeError(format!(
                    "tensor {i} contains a NaN or infinite value"
                )));
            }
        }
        Ok(Self { config, params })
    }

    pub fn param_count(&self) -> usize {
        self.params.iter().map(|p| p.data.len()).sum()
    }

    /// Trains with Adam. `batch` windows share one tape; the loss is their average.
    pub fn train(
        &mut self,
        ids: &[usize],
        steps: usize,
        batch: usize,
        lr: f32,
        rng: &mut Rng,
        mut report: impl FnMut(usize, f32),
    ) -> Result<(), ShapeError> {
        let ctx = self.config.ctx;
        if ids.len() <= ctx + 1 || batch == 0 {
            return Err(ShapeError(
                "need more training text and a batch of at least 1".into(),
            ));
        }
        let mut adam = Adam::new(&self.params, lr);
        let starts = ids.len() - ctx - 1;
        for step in 0..steps {
            let mut tape = Tape::new();
            let vars: Vec<Var> = self.params.iter().map(|p| tape.leaf(p.clone())).collect();
            let mut total: Option<Var> = None;
            for _ in 0..batch {
                let i = rng.below(starts);
                let logits = forward_seq(&mut tape, &self.config, &vars, &ids[i..i + ctx])?;
                let loss = tape.cross_entropy(logits, &ids[i + 1..i + ctx + 1])?;
                total = Some(match total {
                    Some(sum) => tape.add(sum, loss)?,
                    None => loss,
                });
            }
            let total = total.ok_or_else(|| ShapeError("empty batch".into()))?;
            let loss = tape.scale(total, 1.0 / batch as f32);
            tape.backward(loss)?;
            report(step, tape.value(loss).data[0]);
            let grads: Vec<&Tensor> = vars.iter().map(|&v| tape.grad(v)).collect();
            adam.step(&mut self.params, &grads)?;
        }
        Ok(())
    }
}

impl LanguageModel for Gpt {
    fn context_len(&self) -> usize {
        self.config.ctx
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab
    }

    fn next_probs(&self, context: &[usize]) -> Result<Vec<f32>, ShapeError> {
        if context.is_empty() || context.len() > self.config.ctx {
            return Err(ShapeError(format!(
                "need 1 to {} ids of context",
                self.config.ctx
            )));
        }
        let mut tape = Tape::new();
        let vars: Vec<Var> = self.params.iter().map(|p| tape.leaf(p.clone())).collect();
        let logits = forward_seq(&mut tape, &self.config, &vars, context)?;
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

    fn tiny() -> Config {
        Config {
            vocab: 5,
            ctx: 4,
            dim: 4,
            heads: 2,
            layers: 2,
        }
    }

    #[test]
    fn parameter_shapes_match_the_forward_pass() {
        let mut rng = Rng::new(1);
        let m = Gpt::new(tiny(), &mut rng).unwrap();
        assert_eq!(m.params.len(), 2 + 12 * 2 + 2);
        let p = m.next_probs(&[0, 1, 2]).unwrap();
        assert_eq!(p.len(), 5);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn config_errors_are_reported() {
        let mut rng = Rng::new(1);
        assert!(Gpt::new(Config { heads: 3, ..tiny() }, &mut rng).is_err());
        assert!(Gpt::new(
            Config {
                layers: 0,
                ..tiny()
            },
            &mut rng
        )
        .is_err());
        let good = Gpt::new(tiny(), &mut rng).unwrap();
        let mut bad = good.params.clone();
        bad.pop();
        assert!(Gpt::from_params(tiny(), bad).is_err());
        let mut nan = good.params.clone();
        nan[0].data[0] = f32::NAN;
        assert!(Gpt::from_params(tiny(), nan).is_err());
    }

    #[test]
    fn gradient_check_through_the_whole_transformer() {
        let mut rng = Rng::new(12);
        let cfg = tiny();
        let mut m = Gpt::new(cfg, &mut rng).unwrap();
        for p in m.params.iter_mut() {
            p.data
                .iter_mut()
                .for_each(|v| *v += rng.next_normal() * 0.3);
        }
        let err = max_grad_error(&m.params, |t, p| {
            let logits = forward_seq(t, &cfg, p, &[0, 3, 1, 4])?;
            t.cross_entropy(logits, &[3, 1, 4, 2])
        })
        .unwrap();
        assert!(err < 5e-2, "worst relative error {err}");
    }

    #[test]
    fn later_characters_cannot_change_earlier_scores() {
        let mut rng = Rng::new(2);
        let cfg = tiny();
        let m = Gpt::new(cfg, &mut rng).unwrap();
        let mut tape = Tape::new();
        let vars: Vec<Var> = m.params.iter().map(|p| tape.leaf(p.clone())).collect();
        let a = forward_seq(&mut tape, &cfg, &vars, &[1, 2, 3, 4]).unwrap();
        let b = forward_seq(&mut tape, &cfg, &vars, &[1, 2, 3, 0]).unwrap();
        for r in 0..3 {
            assert_eq!(tape.value(a).row(r), tape.value(b).row(r));
        }
    }

    #[test]
    fn learns_a_pattern_that_needs_two_characters_of_memory() {
        // "aabbaabb...": the next character depends on the last two.
        let ids: Vec<usize> = (0..800).map(|i| (i / 2) % 2).collect();
        let mut rng = Rng::new(3);
        let mut m = Gpt::new(
            Config {
                vocab: 2,
                ctx: 6,
                dim: 8,
                heads: 2,
                layers: 1,
            },
            &mut rng,
        )
        .unwrap();
        let before = eval_loss(&m, &ids, 100).unwrap();
        m.train(&ids, 150, 4, 0.02, &mut rng, |_, _| {}).unwrap();
        let after = eval_loss(&m, &ids, 100).unwrap();
        assert!(after < before * 0.3, "loss went {before} -> {after}");
    }
}
