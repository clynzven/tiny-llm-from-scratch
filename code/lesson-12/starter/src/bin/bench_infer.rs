//! Lesson 12 demo: the same model, four ways to run it.
use std::{path::Path, time::Instant};
use tiny_llm::{
    checkpoint::load_gpt,
    infer::InferModel,
    lm::{eval_loss, generate_text},
    loss::split,
    rng::Rng,
    vocab::Vocab,
    CORPUS,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (vocab, gpt) = load_gpt(Path::new("model.ckpt"))
        .map_err(|e| format!("{e} (run `cargo run --release -- train` first)"))?;
    let ids = Vocab::from_text(CORPUS).encode(CORPUS)?;
    let (_, valid) = split(&ids, 0.9);
    let prompt = vocab.encode("kai found a ")?;
    let length = 400;

    let float = InferModel::from_gpt(&gpt, false);
    let int8 = InferModel::from_gpt(&gpt, true);

    let start = Instant::now();
    generate_text(&gpt, &prompt, length, 0.8, &mut Rng::new(1))?;
    let tape = start.elapsed().as_secs_f64();

    // No cache: run the whole window through the plain code for every new character.
    let start = Instant::now();
    let mut out = prompt.clone();
    let mut rng = Rng::new(1);
    for _ in 0..length {
        let from = out.len().saturating_sub(float_ctx(&gpt));
        let probs = tiny_llm::lm::LanguageModel::next_probs(&float, &out[from..])?;
        out.push(tiny_llm::lm::sample_from(&probs, 0.8, &mut rng));
    }
    let plain = start.elapsed().as_secs_f64();

    let start = Instant::now();
    float.generate(&prompt, length, 0.8, &mut Rng::new(1))?;
    let cached = start.elapsed().as_secs_f64();

    let start = Instant::now();
    int8.generate(&prompt, length, 0.8, &mut Rng::new(1))?;
    let quant = start.elapsed().as_secs_f64();

    println!("generating {length} characters");
    println!("{:<34}{:>9}{:>12}", "way to run it", "seconds", "chars/sec");
    for (name, secs) in [
        ("training code (tape)", tape),
        ("plain code, no cache", plain),
        ("KV cache, float32", cached),
        ("KV cache, int8", quant),
    ] {
        println!("{name:<34}{secs:>9.3}{:>12.0}", length as f64 / secs);
    }
    println!(
        "\nweights: float32 {} bytes, int8 {} bytes",
        float.weight_bytes(),
        int8.weight_bytes()
    );
    println!(
        "held-out loss: float32 {:.4}, int8 {:.4}",
        eval_loss(&float, valid, 400)?,
        eval_loss(&int8, valid, 400)?
    );
    Ok(())
}

fn float_ctx(g: &tiny_llm::transformer::Gpt) -> usize {
    g.config.ctx
}
