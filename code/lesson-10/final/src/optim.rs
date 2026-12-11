//! Lesson 9: Adam, the optimizer almost every modern network uses. Plain gradient descent uses one step size for
//! every number; Adam gives each number its own step size from the history of its gradients.

use crate::tensor::{ShapeError, Tensor};

#[derive(Debug, Clone)]
pub struct Adam {
    pub lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    steps: i32,
    m: Vec<Tensor>,
    v: Vec<Tensor>,
}

impl Adam {
    /// Prepares memory for parameters shaped like `params`.
    pub fn new(params: &[Tensor], lr: f32) -> Self {
        let zeros = || {
            params
                .iter()
                .map(|p| Tensor::zeros(p.rows, p.cols))
                .collect::<Vec<_>>()
        };
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            steps: 0,
            m: zeros(),
            v: zeros(),
        }
    }

    /// One update. `grads[i]` must have the same shape as `params[i]`.
    pub fn step(&mut self, params: &mut [Tensor], grads: &[&Tensor]) -> Result<(), ShapeError> {
        if params.len() != self.m.len() || grads.len() != params.len() {
            return Err(ShapeError("parameter count changed".into()));
        }
        self.steps += 1;
        let c1 = 1.0 - self.beta1.powi(self.steps);
        let c2 = 1.0 - self.beta2.powi(self.steps);
        for (i, p) in params.iter_mut().enumerate() {
            if p.data.len() != grads[i].data.len() {
                return Err(ShapeError(format!("gradient {i} has the wrong size")));
            }
            for k in 0..p.data.len() {
                let g = grads[i].data[k];
                let m = &mut self.m[i].data[k];
                let v = &mut self.v[i].data[k];
                *m = self.beta1 * *m + (1.0 - self.beta1) * g;
                *v = self.beta2 * *v + (1.0 - self.beta2) * g * g;
                p.data[k] -= self.lr * (*m / c1) / ((*v / c2).sqrt() + self.eps);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::Tape;

    #[test]
    fn adam_lowers_a_simple_loss() {
        let mut params = vec![Tensor::from_vec(1, 3, vec![0.0, 0.0, 0.0]).unwrap()];
        let mut adam = Adam::new(&params, 0.1);
        let mut last = f32::MAX;
        for _ in 0..60 {
            let mut tape = Tape::new();
            let x = tape.leaf(params[0].clone());
            let loss = tape.cross_entropy(x, &[2]).unwrap();
            tape.backward(loss).unwrap();
            last = tape.value(loss).data[0];
            adam.step(&mut params, &[tape.grad(x)]).unwrap();
        }
        assert!(last < 0.1, "loss only fell to {last}");
    }

    #[test]
    fn wrong_parameter_count_is_an_error() {
        let params = vec![Tensor::zeros(1, 2)];
        let mut adam = Adam::new(&params, 0.1);
        let mut other = vec![Tensor::zeros(1, 2), Tensor::zeros(1, 2)];
        let g = Tensor::zeros(1, 2);
        assert!(adam.step(&mut other, &[&g, &g]).is_err());
    }
}
