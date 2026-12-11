//! Lesson 7: a tensor is a grid of numbers. Everything a transformer does is made of a few grid operations.

use crate::rng::Rng;
use std::fmt;

/// A 2-D grid of `f32`, stored row by row. A single row (`1 x n`) plays the role of a vector.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

/// Returned when two shapes do not fit together.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeError(pub String);

impl fmt::Display for ShapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "shape error: {}", self.0)
    }
}

impl std::error::Error for ShapeError {}

impl Tensor {
    /// A grid of zeros.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Wraps existing numbers. The length must be `rows * cols`.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self, ShapeError> {
        if data.len() != rows * cols {
            return Err(ShapeError(format!(
                "{rows}x{cols} needs {} numbers, got {}",
                rows * cols,
                data.len()
            )));
        }
        Ok(Self { rows, cols, data })
    }

    /// Random starting numbers with the given spread.
    pub fn randn(rows: usize, cols: usize, std: f32, rng: &mut Rng) -> Self {
        Self {
            rows,
            cols,
            data: (0..rows * cols).map(|_| rng.next_normal() * std).collect(),
        }
    }

    /// The number at `(r, c)`.
    pub fn get(&self, r: usize, c: usize) -> f32 {
        self.data[r * self.cols + c]
    }

    /// One row as a slice.
    pub fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    /// Flips rows and columns.
    pub fn transpose(&self) -> Tensor {
        let mut out = Tensor::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                out.data[c * self.rows + r] = self.data[r * self.cols + c];
            }
        }
        out
    }

    /// Element-wise sum of two grids of the same shape.
    pub fn add(&self, other: &Tensor) -> Result<Tensor, ShapeError> {
        if (self.rows, self.cols) != (other.rows, other.cols) {
            return Err(ShapeError(format!(
                "cannot add {}x{} and {}x{}",
                self.rows, self.cols, other.rows, other.cols
            )));
        }
        Ok(Tensor {
            rows: self.rows,
            cols: self.cols,
            data: self
                .data
                .iter()
                .zip(&other.data)
                .map(|(a, b)| a + b)
                .collect(),
        })
    }

    /// Multiplies every number by `k`.
    pub fn scale(&self, k: f32) -> Tensor {
        Tensor {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|x| x * k).collect(),
        }
    }

    fn check_matmul(&self, other: &Tensor) -> Result<(), ShapeError> {
        if self.cols != other.rows {
            return Err(ShapeError(format!(
                "cannot multiply {}x{} by {}x{}",
                self.rows, self.cols, other.rows, other.cols
            )));
        }
        Ok(())
    }

    /// Matrix multiplication, the textbook way: for each output cell, walk a row of `self` and a column of `other`.
    /// The column walk jumps through memory, which is slow.
    pub fn matmul_naive(&self, other: &Tensor) -> Result<Tensor, ShapeError> {
        self.check_matmul(other)?;
        let mut out = Tensor::zeros(self.rows, other.cols);
        for i in 0..self.rows {
            for j in 0..other.cols {
                let mut sum = 0.0;
                for k in 0..self.cols {
                    sum += self.data[i * self.cols + k] * other.data[k * other.cols + j];
                }
                out.data[i * other.cols + j] = sum;
            }
        }
        Ok(out)
    }

    /// Same result, loops reordered (i, k, j) so both inputs and the output are read straight along rows.
    pub fn matmul(&self, other: &Tensor) -> Result<Tensor, ShapeError> {
        self.check_matmul(other)?;
        let mut out = Tensor::zeros(self.rows, other.cols);
        for i in 0..self.rows {
            let out_row = &mut out.data[i * other.cols..(i + 1) * other.cols];
            for k in 0..self.cols {
                let a = self.data[i * self.cols + k];
                let b_row = &other.data[k * other.cols..(k + 1) * other.cols];
                for (o, b) in out_row.iter_mut().zip(b_row) {
                    *o += a * b;
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(rows: usize, cols: usize, v: &[f32]) -> Tensor {
        Tensor::from_vec(rows, cols, v.to_vec()).unwrap()
    }

    #[test]
    fn matmul_known_answer() {
        let a = t(2, 3, &[1., 2., 3., 4., 5., 6.]);
        let b = t(3, 2, &[7., 8., 9., 10., 11., 12.]);
        let expected = t(2, 2, &[58., 64., 139., 154.]);
        assert_eq!(a.matmul(&b).unwrap(), expected);
        assert_eq!(a.matmul_naive(&b).unwrap(), expected);
    }

    #[test]
    fn both_matmuls_agree_on_random_input() {
        let mut rng = Rng::new(5);
        let a = Tensor::randn(7, 9, 1.0, &mut rng);
        let b = Tensor::randn(9, 5, 1.0, &mut rng);
        let (x, y) = (a.matmul(&b).unwrap(), a.matmul_naive(&b).unwrap());
        assert!(x
            .data
            .iter()
            .zip(&y.data)
            .all(|(p, q)| (p - q).abs() < 1e-4));
    }

    #[test]
    fn wrong_shapes_are_errors_not_panics() {
        let a = Tensor::zeros(2, 3);
        assert!(a.matmul(&Tensor::zeros(2, 3)).is_err());
        assert!(a.add(&Tensor::zeros(3, 2)).is_err());
        assert!(Tensor::from_vec(2, 2, vec![1.0]).is_err());
    }

    #[test]
    fn transpose_twice_is_identity() {
        let a = t(2, 3, &[1., 2., 3., 4., 5., 6.]);
        assert_eq!(a.transpose().transpose(), a);
        assert_eq!(a.transpose().get(2, 1), 6.0);
    }
}
