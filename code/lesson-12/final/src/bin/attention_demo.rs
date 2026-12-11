//! Lesson 10 demo: train a one-head attention model and look at what each character pays attention to.
use tiny_llm::{
    attention::AttnLm,
    lm::{eval_loss, generate_text},
    loss::split,
    rng::Rng,
    vocab::Vocab,
    CORPUS,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let vocab = Vocab::from_text(CORPUS);
    let ids = vocab.encode(CORPUS)?;
    let (train, valid) = split(&ids, 0.9);
    let mut rng = Rng::new(11);
    let mut model = AttnLm::new(vocab.len(), 32, 32, &mut rng);
    println!(
        "one attention head: {} numbers to learn",
        model.param_count()
    );
    model.train(train, 4000, 8, 0.01, &mut rng, |step, loss| {
        if step % 500 == 0 {
            println!("step {step:>5}  loss {loss:.3}");
        }
    })?;
    println!("held-out loss: {:.3}", eval_loss(&model, valid, 400)?);

    let text = "tavo and nori went to the hill.";
    let chars: Vec<char> = text.chars().collect();
    let weights = model.attention_map(&vocab.encode(text)?)?;
    println!("\nwhat each character looks at most:");
    for r in [9, 16, 22, 30] {
        let (best, w) = (0..=r)
            .map(|c| (c, weights.get(r, c)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .ok_or("empty row")?;
        println!(
            "  '{}' (position {r}) -> '{}' (position {best}), weight {w:.2}",
            chars[r], chars[best]
        );
    }

    let prompt = vocab.encode("kai found a ")?;
    let out = generate_text(&model, &prompt, 120, 0.8, &mut rng)?;
    println!("\n{}", vocab.decode(&out)?);
    Ok(())
}
