//! Tiny LLM from Scratch in Rust (ClynzVen Code Academy).
pub mod autograd;
pub mod bigram;
pub mod bigram_sgd;
pub mod checkpoint;
pub mod loss;
pub mod rng;
pub mod sampling;
pub mod tensor;
pub mod vocab;

/// The story corpus every lesson trains on (original text written for this course).
pub const CORPUS: &str = include_str!("../data/stories.txt");
