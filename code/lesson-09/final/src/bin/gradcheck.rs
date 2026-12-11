//! Lesson 8 demo: autograd versus finite differences, then a broken backward pass that the check catches.
use tiny_llm::{
    autograd::{max_grad_error, Tape, Var},
    rng::Rng,
    tensor::{ShapeError, Tensor},
};

fn network(t: &mut Tape, p: &[Var]) -> Result<Var, ShapeError> {
    let e = t.gather(p[0], &[0, 3, 5, 3])?;
    let h = t.matmul(e, p[1])?;
    let h = t.add_bias(h, p[2])?;
    let h = t.relu(h);
    let logits = t.matmul(h, p[3])?;
    t.cross_entropy(logits, &[1, 2, 0, 4])
}

fn main() -> Result<(), ShapeError> {
    let mut rng = Rng::new(3);
    let params = vec![
        Tensor::randn(6, 4, 0.5, &mut rng),
        Tensor::randn(4, 5, 0.5, &mut rng),
        Tensor::randn(1, 5, 0.5, &mut rng),
        Tensor::randn(5, 6, 0.5, &mut rng),
    ];
    let count: usize = params.iter().map(|p| p.data.len()).sum();
    let err = max_grad_error(&params, network)?;
    println!("checked {count} numbers in 4 parameters");
    println!("largest relative error: {err:.2e}");
    println!(
        "{}",
        if err < 2e-2 {
            "gradients are correct"
        } else {
            "gradients are WRONG"
        }
    );
    Ok(())
}
