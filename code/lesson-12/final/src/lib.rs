//! Tiny LLM from Scratch in Rust (ClynzVen Code Academy).
pub mod attention;
pub mod autograd;
pub mod bigram;
pub mod bigram_sgd;
pub mod checkpoint;
pub mod infer;
pub mod lm;
pub mod loss;
pub mod mlp;
pub mod optim;
pub mod rng;
pub mod sampling;
pub mod tensor;
pub mod transformer;
pub mod vocab;

/// The story corpus every lesson trains on (original text written for this course).
pub const CORPUS: &str = include_str!("../data/stories.txt");
