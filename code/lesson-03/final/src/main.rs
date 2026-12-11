use tiny_llm::{bigram::Bigram, rng::Rng, sampling::generate, vocab::Vocab, CORPUS};

fn main() -> Result<(), String> {
    let vocab = Vocab::from_text(CORPUS);
    let ids = vocab.encode(CORPUS)?;
    let mut model = Bigram::new(vocab.len());
    model.fit(&ids);

    let start = vocab.encode("k")?[0];
    for temperature in [0.5, 1.0, 1.5] {
        let mut rng = Rng::new(42);
        let out = generate(&model, start, 70, temperature, &mut rng)?;
        println!("temperature {temperature}: {}", vocab.decode(&out)?);
    }
    Ok(())
}
