//! Lesson 9 demo: a window of 8 characters beats the counting model.
use tiny_llm::{
    bigram::Bigram,
    lm::{eval_loss, generate_text},
    loss::{average_loss, split},
    mlp::Mlp,
    rng::Rng,
    vocab::Vocab,
    CORPUS,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let vocab = Vocab::from_text(CORPUS);
    let ids = vocab.encode(CORPUS)?;
    let (train, valid) = split(&ids, 0.9);

    let mut counting = Bigram::new(vocab.len());
    counting.fit(train);
    println!(
        "counting model held-out loss: {:.3}",
        average_loss(&counting, valid)?
    );

    let mut rng = Rng::new(7);
    let mut model = Mlp::new(vocab.len(), 8, 16, 64, &mut rng);
    println!("MLP: {} numbers to learn", model.param_count());
    model.train(train, 4000, 64, 0.01, &mut rng, |step, loss| {
        if step % 500 == 0 {
            println!("step {step:>5}  loss {loss:.3}");
        }
    })?;
    println!("MLP held-out loss: {:.3}", eval_loss(&model, valid, 3000)?);

    let prompt = vocab.encode("kai found a ")?;
    let out = generate_text(&model, &prompt, 140, 0.8, &mut rng)?;
    println!("\n{}", vocab.decode(&out)?);
    Ok(())
}
