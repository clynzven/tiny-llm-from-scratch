//! Lesson 7 demo: the same multiplication, two loop orders.
use std::time::Instant;
use tiny_llm::{rng::Rng, tensor::Tensor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut rng = Rng::new(1);
    let n = 384;
    let a = Tensor::randn(n, n, 1.0, &mut rng);
    let b = Tensor::randn(n, n, 1.0, &mut rng);

    let start = Instant::now();
    let slow = a.matmul_naive(&b)?;
    let naive = start.elapsed();

    let start = Instant::now();
    let fast = a.matmul(&b)?;
    let better = start.elapsed();

    let worst = slow
        .data
        .iter()
        .zip(&fast.data)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    println!("{n}x{n} matmul");
    println!("naive (i, j, k): {naive:?}");
    println!("reordered (i, k, j): {better:?}");
    println!(
        "speed-up: {:.1}x, biggest difference between results: {worst:.1e}",
        naive.as_secs_f64() / better.as_secs_f64()
    );
    Ok(())
}
