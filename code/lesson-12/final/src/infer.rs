//! Lesson 12: fast local inference. Three ideas on top of the trained GPT:
//! 1. run the forward pass without the training tape (no gradients needed),
//! 2. a KV cache: remember every earlier key and value, so each new character costs one row of work, not the whole text,
//! 3. int8 weights: store each weight in one byte plus a scale, a quarter of the memory.

use crate::{
    autograd::gelu,
    lm::{sample_from, LanguageModel},
    rng::Rng,
    tensor::{ShapeError, Tensor},
    transformer::{Config, Gpt},
};

/// A weight matrix stored as int8 with one scale per output column.
#[derive(Debug, Clone)]
pub struct QMat {
    rows: usize,
    cols: usize,
    scales: Vec<f32>,
    q: Vec<i8>,
}

impl QMat {
    pub fn from_tensor(t: &Tensor) -> Self {
        let mut scales = vec![0.0f32; t.cols];
        for r in 0..t.rows {
            for (c, s) in scales.iter_mut().enumerate() {
                *s = s.max(t.data[r * t.cols + c].abs());
            }
        }
        scales
            .iter_mut()
            .for_each(|s| *s = if *s == 0.0 { 1.0 } else { *s / 127.0 });
        let q = t
            .data
            .iter()
            .enumerate()
            .map(|(i, v)| (v / scales[i % t.cols]).round().clamp(-127.0, 127.0) as i8)
            .collect();
        Self {
            rows: t.rows,
            cols: t.cols,
            scales,
            q,
        }
    }

    /// Back to floats, to measure how much the rounding changed.
    pub fn dequantize(&self) -> Tensor {
        let data = self
            .q
            .iter()
            .enumerate()
            .map(|(i, &q)| q as f32 * self.scales[i % self.cols])
            .collect();
        Tensor {
            rows: self.rows,
            cols: self.cols,
            data,
        }
    }
}

#[derive(Debug, Clone)]
enum Weights {
    F32(Tensor),
    Int8(QMat),
}

impl Weights {
    fn new(t: &Tensor, quantize: bool) -> Self {
        if quantize {
            Self::Int8(QMat::from_tensor(t))
        } else {
            Self::F32(t.clone())
        }
    }

    /// `x` (a row vector) times this matrix.
    fn vec_mul(&self, x: &[f32]) -> Vec<f32> {
        match self {
            Self::F32(w) => {
                let mut out = vec![0.0f32; w.cols];
                for (i, xi) in x.iter().enumerate() {
                    for (o, wij) in out.iter_mut().zip(w.row(i)) {
                        *o += xi * wij;
                    }
                }
                out
            }
            Self::Int8(w) => {
                let mut out = vec![0.0f32; w.cols];
                for (i, xi) in x.iter().enumerate() {
                    for (o, q) in out.iter_mut().zip(&w.q[i * w.cols..(i + 1) * w.cols]) {
                        *o += xi * *q as f32;
                    }
                }
                out.iter_mut().zip(&w.scales).for_each(|(o, s)| *o *= s);
                out
            }
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Self::F32(w) => w.data.len() * 4,
            Self::Int8(w) => w.q.len() + w.scales.len() * 4,
        }
    }
}

#[derive(Debug, Clone)]
struct LayerWeights {
    ln1: (Vec<f32>, Vec<f32>),
    wq: Weights,
    wk: Weights,
    wv: Weights,
    wo: Weights,
    ln2: (Vec<f32>, Vec<f32>),
    w1: Weights,
    b1: Vec<f32>,
    w2: Weights,
    b2: Vec<f32>,
}

/// Everything remembered about the text so far: one key row and one value row per layer and position.
#[derive(Debug, Clone)]
pub struct KvCache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    len: usize,
}

impl KvCache {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn clear(&mut self) {
        self.keys.iter_mut().for_each(Vec::clear);
        self.values.iter_mut().for_each(Vec::clear);
        self.len = 0;
    }
}

#[derive(Debug, Clone)]
pub struct InferModel {
    config: Config,
    tok: Tensor,
    pos: Tensor,
    layers: Vec<LayerWeights>,
    ln_f: (Vec<f32>, Vec<f32>),
}

fn layer_norm(x: &[f32], gain: &[f32], bias: &[f32]) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + 1e-5).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, v)| (v - mean) * inv * gain[i] + bias[i])
        .collect()
}

fn softmax(scores: &mut [f32]) {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    scores.iter_mut().for_each(|s| *s = (*s - max).exp());
    let sum: f32 = scores.iter().sum();
    scores.iter_mut().for_each(|s| *s /= sum);
}

impl InferModel {
    /// Copies the trained weights. With `quantize`, the six big matrices of every layer become int8.
    pub fn from_gpt(gpt: &Gpt, quantize: bool) -> Self {
        let p = &gpt.params;
        let row = |t: &Tensor| t.data.clone();
        let layers = (0..gpt.config.layers)
            .map(|l| {
                let b = &p[2 + 12 * l..2 + 12 * (l + 1)];
                LayerWeights {
                    ln1: (row(&b[0]), row(&b[1])),
                    wq: Weights::new(&b[2], quantize),
                    wk: Weights::new(&b[3], quantize),
                    wv: Weights::new(&b[4], quantize),
                    wo: Weights::new(&b[5], quantize),
                    ln2: (row(&b[6]), row(&b[7])),
                    w1: Weights::new(&b[8], quantize),
                    b1: row(&b[9]),
                    w2: Weights::new(&b[10], quantize),
                    b2: row(&b[11]),
                }
            })
            .collect();
        let n = p.len();
        Self {
            config: gpt.config,
            tok: p[0].clone(),
            pos: p[1].clone(),
            layers,
            ln_f: (row(&p[n - 2]), row(&p[n - 1])),
        }
    }

    pub fn new_cache(&self) -> KvCache {
        KvCache {
            keys: vec![Vec::new(); self.config.layers],
            values: vec![Vec::new(); self.config.layers],
            len: 0,
        }
    }

    /// Bytes used by all weights.
    pub fn weight_bytes(&self) -> usize {
        let mats: usize = self
            .layers
            .iter()
            .map(|l| {
                [&l.wq, &l.wk, &l.wv, &l.wo, &l.w1, &l.w2]
                    .iter()
                    .map(|w| w.bytes())
                    .sum::<usize>()
            })
            .sum();
        let small: usize = self
            .layers
            .iter()
            .map(|l| {
                (l.ln1.0.len()
                    + l.ln1.1.len()
                    + l.ln2.0.len()
                    + l.ln2.1.len()
                    + l.b1.len()
                    + l.b2.len())
                    * 4
            })
            .sum::<usize>()
            + (self.ln_f.0.len() + self.ln_f.1.len()) * 4;
        mats + small + (self.tok.data.len() + self.pos.data.len()) * 4
    }

    /// Feeds one character and returns the probabilities for the next one. Costs one row of work per layer.
    pub fn step(&self, cache: &mut KvCache, token: usize) -> Result<Vec<f32>, ShapeError> {
        let c = &self.config;
        if token >= c.vocab {
            return Err(ShapeError(format!(
                "token {token} is outside the vocabulary of {}",
                c.vocab
            )));
        }
        if cache.len >= c.ctx {
            return Err(ShapeError(format!(
                "the cache is full ({} positions)",
                c.ctx
            )));
        }
        let (d, hd) = (c.dim, c.dim / c.heads);
        let mut x: Vec<f32> = self
            .tok
            .row(token)
            .iter()
            .zip(self.pos.row(cache.len))
            .map(|(a, b)| a + b)
            .collect();
        let n = cache.len + 1;
        for (l, w) in self.layers.iter().enumerate() {
            let h = layer_norm(&x, &w.ln1.0, &w.ln1.1);
            let q = w.wq.vec_mul(&h);
            cache.keys[l].extend(w.wk.vec_mul(&h));
            cache.values[l].extend(w.wv.vec_mul(&h));
            let mut merged = vec![0.0f32; d];
            for head in 0..c.heads {
                let range = head * hd..(head + 1) * hd;
                let mut scores: Vec<f32> = (0..n)
                    .map(|t| {
                        let key = &cache.keys[l][t * d + range.start..t * d + range.end];
                        q[range.clone()]
                            .iter()
                            .zip(key)
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            / (hd as f32).sqrt()
                    })
                    .collect();
                softmax(&mut scores);
                for (t, weight) in scores.iter().enumerate() {
                    let value = &cache.values[l][t * d + range.start..t * d + range.end];
                    for (o, v) in merged[range.clone()].iter_mut().zip(value) {
                        *o += weight * v;
                    }
                }
            }
            for (xi, a) in x.iter_mut().zip(w.wo.vec_mul(&merged)) {
                *xi += a;
            }
            let h = layer_norm(&x, &w.ln2.0, &w.ln2.1);
            let mut h = w.w1.vec_mul(&h);
            h.iter_mut().zip(&w.b1).for_each(|(v, b)| *v = gelu(*v + b));
            for ((xi, a), b) in x.iter_mut().zip(w.w2.vec_mul(&h)).zip(&w.b2) {
                *xi += a + b;
            }
        }
        cache.len = n;
        let x = layer_norm(&x, &self.ln_f.0, &self.ln_f.1);
        let mut logits: Vec<f32> = (0..c.vocab)
            .map(|j| x.iter().zip(self.tok.row(j)).map(|(a, b)| a * b).sum())
            .collect();
        softmax(&mut logits);
        Ok(logits)
    }

    /// Feeds several characters and returns the probabilities after the last one.
    pub fn feed(&self, cache: &mut KvCache, tokens: &[usize]) -> Result<Vec<f32>, ShapeError> {
        let mut probs = Err(ShapeError("nothing to feed".into()));
        for &t in tokens {
            probs = Ok(self.step(cache, t)?);
        }
        probs
    }

    /// Writes `length` characters after `prompt`. When the cache fills up, it is rebuilt from the most recent half.
    pub fn generate(
        &self,
        prompt: &[usize],
        length: usize,
        temperature: f32,
        rng: &mut Rng,
    ) -> Result<Vec<usize>, ShapeError> {
        if prompt.is_empty() || !(temperature.is_finite() && temperature > 0.0) {
            return Err(ShapeError(
                "need a prompt and a temperature above zero".into(),
            ));
        }
        let ctx = self.config.ctx;
        let mut out = prompt.to_vec();
        let mut cache = self.new_cache();
        let mut probs = self.feed(&mut cache, &out[out.len().saturating_sub(ctx - 1)..])?;
        for _ in 0..length {
            let next = sample_from(&probs, temperature, rng);
            out.push(next);
            probs = if cache.len >= ctx {
                cache.clear();
                self.feed(&mut cache, &out[out.len() - ctx / 2..])?
            } else {
                self.step(&mut cache, next)?
            };
        }
        Ok(out)
    }
}

impl LanguageModel for InferModel {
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
        self.feed(&mut self.new_cache(), context)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> Gpt {
        let cfg = Config {
            vocab: 7,
            ctx: 12,
            dim: 8,
            heads: 2,
            layers: 2,
        };
        let mut rng = Rng::new(21);
        let mut g = Gpt::new(cfg, &mut rng).unwrap();
        for p in g.params.iter_mut() {
            p.data
                .iter_mut()
                .for_each(|v| *v += rng.next_normal() * 0.2);
        }
        g
    }

    #[test]
    fn cached_scores_match_the_training_code_at_every_position() {
        let gpt = model();
        let fast = InferModel::from_gpt(&gpt, false);
        let ids = [3, 1, 4, 1, 5, 2, 6, 0, 3, 3, 1];
        let mut cache = fast.new_cache();
        for (i, &t) in ids.iter().enumerate() {
            let cached = fast.step(&mut cache, t).unwrap();
            let slow = gpt.next_probs(&ids[..=i]).unwrap();
            for (a, b) in cached.iter().zip(&slow) {
                assert!(
                    (a - b).abs() < 1e-4,
                    "position {i}: cached {a}, training code {b}"
                );
            }
        }
    }

    #[test]
    fn int8_rounding_error_is_at_most_half_a_step() {
        let mut rng = Rng::new(5);
        let t = Tensor::randn(6, 9, 1.0, &mut rng);
        let q = QMat::from_tensor(&t);
        let back = q.dequantize();
        for (i, (a, b)) in t.data.iter().zip(&back.data).enumerate() {
            assert!((a - b).abs() <= q.scales[i % 9] * 0.5 + 1e-6);
        }
    }

    #[test]
    fn int8_model_stays_close_to_the_float_model() {
        let gpt = model();
        let (f, q) = (
            InferModel::from_gpt(&gpt, false),
            InferModel::from_gpt(&gpt, true),
        );
        let ids = [3, 1, 4, 1, 5, 2];
        let (pf, pq) = (f.next_probs(&ids).unwrap(), q.next_probs(&ids).unwrap());
        let drift: f32 = pf.iter().zip(&pq).map(|(a, b)| (a - b).abs()).sum();
        assert!(drift < 0.1, "probabilities moved by {drift}");
        assert!(q.weight_bytes() < f.weight_bytes());
    }

    #[test]
    fn generation_runs_past_the_context_length() {
        let fast = InferModel::from_gpt(&model(), true);
        let out = fast
            .generate(&[1, 2, 3], 40, 0.8, &mut Rng::new(1))
            .unwrap();
        assert_eq!(out.len(), 43);
        assert!(out.iter().all(|&t| t < 7));
    }

    #[test]
    fn nan_temperature_is_an_error() {
        let fast = InferModel::from_gpt(&model(), false);
        assert!(fast.generate(&[1], 3, f32::NAN, &mut Rng::new(1)).is_err());
    }

    #[test]
    fn bad_input_is_an_error() {
        let fast = InferModel::from_gpt(&model(), false);
        let mut cache = fast.new_cache();
        assert!(fast.step(&mut cache, 7).is_err());
        for _ in 0..12 {
            fast.step(&mut cache, 1).unwrap();
        }
        assert!(fast.step(&mut cache, 1).is_err());
        assert!(fast.generate(&[], 5, 1.0, &mut Rng::new(1)).is_err());
        assert!(fast.next_probs(&[0; 13]).is_err());
    }
}
