//! Lesson 8: automatic gradients. Every operation writes itself on a tape while it runs forward;
//! `backward` then walks the tape in reverse and hands each operation the gradient that flows back to it.

use crate::tensor::{ShapeError, Tensor};

/// A handle to one value on the tape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Var(pub usize);

#[derive(Debug, Clone)]
enum Op {
    Leaf,
    Add(Var, Var),
    AddBias(Var, Var),
    MatMul(Var, Var),
    Relu(Var),
    Scale(Var, f32),
    MatMulT(Var, Var),
    SoftmaxCausal(Var),
    Reshape(Var),
    Gather { table: Var, ids: Vec<usize> },
    CrossEntropy { logits: Var, targets: Vec<usize> },
}

#[derive(Debug, Clone)]
struct Node {
    value: Tensor,
    grad: Tensor,
    op: Op,
}

/// The recording of one forward pass. Build a new tape for every training step.
#[derive(Debug, Default)]
pub struct Tape {
    nodes: Vec<Node>,
}

fn accumulate(target: &mut Tensor, extra: &Tensor) {
    for (t, e) in target.data.iter_mut().zip(&extra.data) {
        *t += e;
    }
}

/// Adds `extra` into `target` element by element when both hold the same count of numbers but maybe other shapes.
fn accumulate_flat(target: &mut Tensor, extra: &Tensor) {
    accumulate(target, extra);
}

impl Tape {
    pub fn new() -> Self {
        Self::default()
    }

    fn push(&mut self, value: Tensor, op: Op) -> Var {
        let grad = Tensor::zeros(value.rows, value.cols);
        self.nodes.push(Node { value, grad, op });
        Var(self.nodes.len() - 1)
    }

    /// Puts a starting value (an input or a parameter) on the tape.
    pub fn leaf(&mut self, value: Tensor) -> Var {
        self.push(value, Op::Leaf)
    }

    pub fn value(&self, v: Var) -> &Tensor {
        &self.nodes[v.0].value
    }

    /// The gradient of the loss with respect to `v`, valid after [`Tape::backward`].
    pub fn grad(&self, v: Var) -> &Tensor {
        &self.nodes[v.0].grad
    }

    pub fn add(&mut self, a: Var, b: Var) -> Result<Var, ShapeError> {
        let out = self.value(a).add(self.value(b))?;
        Ok(self.push(out, Op::Add(a, b)))
    }

    /// Adds a `1 x n` bias row to every row of `x`.
    pub fn add_bias(&mut self, x: Var, bias: Var) -> Result<Var, ShapeError> {
        let (xv, bv) = (self.value(x), self.value(bias));
        if bv.rows != 1 || bv.cols != xv.cols {
            return Err(ShapeError(format!(
                "bias must be 1x{}, got {}x{}",
                xv.cols, bv.rows, bv.cols
            )));
        }
        let mut out = xv.clone();
        for r in 0..out.rows {
            for c in 0..out.cols {
                out.data[r * out.cols + c] += bv.data[c];
            }
        }
        Ok(self.push(out, Op::AddBias(x, bias)))
    }

    pub fn matmul(&mut self, a: Var, b: Var) -> Result<Var, ShapeError> {
        let out = self.value(a).matmul(self.value(b))?;
        Ok(self.push(out, Op::MatMul(a, b)))
    }

    pub fn relu(&mut self, x: Var) -> Var {
        let mut out = self.value(x).clone();
        for v in &mut out.data {
            *v = v.max(0.0);
        }
        self.push(out, Op::Relu(x))
    }

    /// Multiplies every number by the constant `k`.
    pub fn scale(&mut self, x: Var, k: f32) -> Var {
        let out = self.value(x).scale(k);
        self.push(out, Op::Scale(x, k))
    }

    /// `a` times the transpose of `b`: row i of the result holds the dot product of row i of `a` with every row of `b`.
    pub fn matmul_t(&mut self, a: Var, b: Var) -> Result<Var, ShapeError> {
        let out = self.value(a).matmul(&self.value(b).transpose())?;
        Ok(self.push(out, Op::MatMulT(a, b)))
    }

    /// Softmax over each row of a square matrix, where row i may only look at columns 0..=i.
    /// Everything to the right of the diagonal gets weight exactly zero.
    pub fn softmax_causal(&mut self, x: Var) -> Result<Var, ShapeError> {
        let v = self.value(x);
        if v.rows != v.cols {
            return Err(ShapeError(format!(
                "causal softmax needs a square matrix, got {}x{}",
                v.rows, v.cols
            )));
        }
        let n = v.rows;
        let mut out = Tensor::zeros(n, n);
        for i in 0..n {
            let row = &v.data[i * n..i * n + i + 1];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|x| (x - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (j, e) in exps.iter().enumerate() {
                out.data[i * n + j] = e / sum;
            }
        }
        Ok(self.push(out, Op::SoftmaxCausal(x)))
    }

    /// Re-reads the same numbers with another shape (rows are laid out one after another, so nothing moves).
    pub fn reshape(&mut self, x: Var, rows: usize, cols: usize) -> Result<Var, ShapeError> {
        let out = Tensor::from_vec(rows, cols, self.value(x).data.clone())?;
        Ok(self.push(out, Op::Reshape(x)))
    }

    /// Looks up one row of `table` per id (an embedding lookup).
    pub fn gather(&mut self, table: Var, ids: &[usize]) -> Result<Var, ShapeError> {
        let t = self.value(table);
        let mut out = Tensor::zeros(ids.len(), t.cols);
        for (i, &id) in ids.iter().enumerate() {
            if id >= t.rows {
                return Err(ShapeError(format!(
                    "id {id} is outside a table with {} rows",
                    t.rows
                )));
            }
            out.data[i * t.cols..(i + 1) * t.cols].copy_from_slice(t.row(id));
        }
        Ok(self.push(
            out,
            Op::Gather {
                table,
                ids: ids.to_vec(),
            },
        ))
    }

    /// Average cross-entropy of the rows of `logits` against the target ids. The result is `1 x 1`.
    pub fn cross_entropy(&mut self, logits: Var, targets: &[usize]) -> Result<Var, ShapeError> {
        let l = self.value(logits);
        if l.rows != targets.len() || l.rows == 0 {
            return Err(ShapeError(format!(
                "{} rows of logits but {} targets",
                l.rows,
                targets.len()
            )));
        }
        let mut total = 0.0f32;
        for (r, &t) in targets.iter().enumerate() {
            if t >= l.cols {
                return Err(ShapeError(format!(
                    "target {t} is outside {} classes",
                    l.cols
                )));
            }
            let row = l.row(r);
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let log_sum = row.iter().map(|x| (x - max).exp()).sum::<f32>().ln() + max;
            total += log_sum - row[t];
        }
        let loss = Tensor::from_vec(1, 1, vec![total / targets.len() as f32])?;
        Ok(self.push(
            loss,
            Op::CrossEntropy {
                logits,
                targets: targets.to_vec(),
            },
        ))
    }

    /// Fills in the gradient of every value that `loss` depends on. `loss` must be `1 x 1`.
    pub fn backward(&mut self, loss: Var) -> Result<(), ShapeError> {
        if self.nodes[loss.0].value.data.len() != 1 {
            return Err(ShapeError(
                "backward needs a single number as the loss".into(),
            ));
        }
        for n in &mut self.nodes {
            n.grad.data.iter_mut().for_each(|g| *g = 0.0);
        }
        self.nodes[loss.0].grad.data[0] = 1.0;
        // Later nodes only depend on earlier ones, so walking backwards visits every node after all of its users.
        for i in (0..=loss.0).rev() {
            let g = self.nodes[i].grad.clone();
            match self.nodes[i].op.clone() {
                Op::Leaf => {}
                Op::Add(a, b) => {
                    accumulate(&mut self.nodes[a.0].grad, &g);
                    accumulate(&mut self.nodes[b.0].grad, &g);
                }
                Op::AddBias(x, bias) => {
                    accumulate(&mut self.nodes[x.0].grad, &g);
                    let cols = g.cols;
                    for r in 0..g.rows {
                        for c in 0..cols {
                            self.nodes[bias.0].grad.data[c] += g.data[r * cols + c];
                        }
                    }
                }
                Op::MatMul(a, b) => {
                    let da = g.matmul(&self.nodes[b.0].value.transpose())?;
                    let db = self.nodes[a.0].value.transpose().matmul(&g)?;
                    accumulate(&mut self.nodes[a.0].grad, &da);
                    accumulate(&mut self.nodes[b.0].grad, &db);
                }
                Op::Relu(x) => {
                    let mut dx = g;
                    for (d, v) in dx.data.iter_mut().zip(&self.nodes[x.0].value.data) {
                        if *v <= 0.0 {
                            *d = 0.0;
                        }
                    }
                    accumulate(&mut self.nodes[x.0].grad, &dx);
                }
                Op::Scale(x, k) => {
                    accumulate(&mut self.nodes[x.0].grad, &g.scale(k));
                }
                Op::MatMulT(a, b) => {
                    let da = g.matmul(&self.nodes[b.0].value)?;
                    let db = g.transpose().matmul(&self.nodes[a.0].value)?;
                    accumulate(&mut self.nodes[a.0].grad, &da);
                    accumulate(&mut self.nodes[b.0].grad, &db);
                }
                Op::SoftmaxCausal(x) => {
                    let y = &self.nodes[i].value;
                    let n = y.rows;
                    let mut dx = Tensor::zeros(n, n);
                    for r in 0..n {
                        let dot: f32 = (0..=r).map(|c| g.data[r * n + c] * y.data[r * n + c]).sum();
                        for c in 0..=r {
                            dx.data[r * n + c] = y.data[r * n + c] * (g.data[r * n + c] - dot);
                        }
                    }
                    accumulate(&mut self.nodes[x.0].grad, &dx);
                }
                Op::Reshape(x) => {
                    accumulate_flat(&mut self.nodes[x.0].grad, &g);
                }
                Op::Gather { table, ids } => {
                    let cols = g.cols;
                    for (i, &id) in ids.iter().enumerate() {
                        for c in 0..cols {
                            self.nodes[table.0].grad.data[id * cols + c] += g.data[i * cols + c];
                        }
                    }
                }
                Op::CrossEntropy { logits, targets } => {
                    let upstream = g.data[0];
                    let l = &self.nodes[logits.0].value;
                    let n = targets.len() as f32;
                    let mut d = Tensor::zeros(l.rows, l.cols);
                    for (r, &t) in targets.iter().enumerate() {
                        let row = l.row(r);
                        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let sum: f32 = row.iter().map(|x| (x - max).exp()).sum();
                        for (c, x) in row.iter().enumerate() {
                            let p = (x - max).exp() / sum;
                            d.data[r * l.cols + c] =
                                (p - if c == t { 1.0 } else { 0.0 }) * upstream / n;
                        }
                    }
                    accumulate(&mut self.nodes[logits.0].grad, &d);
                }
            }
        }
        Ok(())
    }
}

/// Compares autograd with finite differences for every number in every parameter.
/// `build` runs the forward pass on a fresh tape and returns the loss. The result is the largest relative error.
pub fn max_grad_error<F>(params: &[Tensor], build: F) -> Result<f32, ShapeError>
where
    F: Fn(&mut Tape, &[Var]) -> Result<Var, ShapeError>,
{
    let loss_of = |ps: &[Tensor]| -> Result<f32, ShapeError> {
        let mut tape = Tape::new();
        let vars: Vec<Var> = ps.iter().map(|p| tape.leaf(p.clone())).collect();
        let loss = build(&mut tape, &vars)?;
        Ok(tape.value(loss).data[0])
    };
    let mut tape = Tape::new();
    let vars: Vec<Var> = params.iter().map(|p| tape.leaf(p.clone())).collect();
    let loss = build(&mut tape, &vars)?;
    tape.backward(loss)?;

    let eps = 5e-3f32;
    let mut worst = 0.0f32;
    for (pi, p) in params.iter().enumerate() {
        for k in 0..p.data.len() {
            let mut hi = params.to_vec();
            hi[pi].data[k] += eps;
            let mut lo = params.to_vec();
            lo[pi].data[k] -= eps;
            let numeric = (loss_of(&hi)? - loss_of(&lo)?) / (2.0 * eps);
            let analytic = tape.grad(vars[pi]).data[k];
            // The 1e-2 keeps tiny gradients from dominating: f32 noise in the loss is about 1e-4 at this step size.
            let err = (numeric - analytic).abs() / (numeric.abs() + analytic.abs() + 1e-2);
            worst = worst.max(err);
        }
    }
    Ok(worst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn matmul_gradient_known_answer() {
        // loss = mean cross-entropy; but first check plain algebra: y = a*b, dy/da = g * bT.
        let mut tape = Tape::new();
        let a = tape.leaf(Tensor::from_vec(1, 2, vec![1.0, 2.0]).unwrap());
        let b = tape.leaf(Tensor::from_vec(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap());
        let y = tape.matmul(a, b).unwrap();
        let loss = tape.cross_entropy(y, &[0]).unwrap();
        tape.backward(loss).unwrap();
        // softmax of [1, 2] is [0.2689, 0.7311]; target 0 gives gradient [p0 - 1, p1] on y.
        let gy = tape.grad(y);
        assert!((gy.data[0] + 0.7311).abs() < 1e-3 && (gy.data[1] - 0.7311).abs() < 1e-3);
        // identity matrix: the gradient on `a` equals the gradient on `y`.
        assert!((tape.grad(a).data[0] - gy.data[0]).abs() < 1e-6);
    }

    #[test]
    fn small_network_passes_the_gradient_check() {
        let mut rng = Rng::new(3);
        let params = vec![
            Tensor::randn(6, 4, 0.5, &mut rng), // embedding table
            Tensor::randn(4, 5, 0.5, &mut rng), // w1
            Tensor::randn(1, 5, 0.5, &mut rng), // b1
            Tensor::randn(5, 6, 0.5, &mut rng), // w2
        ];
        let err = max_grad_error(&params, |t, p| {
            let e = t.gather(p[0], &[0, 3, 5, 3])?;
            let h = t.matmul(e, p[1])?;
            let h = t.add_bias(h, p[2])?;
            let h = t.relu(h);
            let logits = t.matmul(h, p[3])?;
            t.cross_entropy(logits, &[1, 2, 0, 4])
        })
        .unwrap();
        assert!(err < 2e-2, "worst relative error {err}");
    }

    #[test]
    fn add_and_shared_use_accumulate() {
        // x is used twice: loss depends on x + x, so its gradient must be doubled.
        let params = vec![Tensor::from_vec(1, 3, vec![0.3, -0.2, 0.5]).unwrap()];
        let err = max_grad_error(&params, |t, p| {
            let doubled = t.add(p[0], p[0])?;
            t.cross_entropy(doubled, &[2])
        })
        .unwrap();
        assert!(err < 1e-2, "worst relative error {err}");
    }

    #[test]
    fn bad_inputs_are_errors() {
        let mut tape = Tape::new();
        let table = tape.leaf(Tensor::zeros(3, 2));
        assert!(tape.gather(table, &[3]).is_err());
        let x = tape.leaf(Tensor::zeros(2, 2));
        assert!(tape.cross_entropy(x, &[0]).is_err());
        assert!(tape.cross_entropy(x, &[0, 2]).is_err());
        assert!(tape.backward(x).is_err());
    }
}
