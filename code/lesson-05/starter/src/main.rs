use tiny_llm::{
    bigram::Bigram,
    bigram_sgd::BigramSgd,
    loss::{average_loss, split},
    rng::Rng,
    vocab::Vocab,
    CORPUS,
};

fn main() -> Result<(), String> {
    let vocab = Vocab::from_text(CORPUS);
    let ids = vocab.encode(CORPUS)?;
    let (train, valid) = split(&ids, 0.9);

    let mut model = BigramSgd::new(vocab.len());
    let mut rng = Rng::new(1);
    model.train(train, 2000, 256, 2.0, &mut rng, |step, loss| {
        if step % 250 == 0 {
            println!("step {step:>4}  loss {loss:.3}");
        }
    });

    let mut counted = Bigram::new(vocab.len());
    counted.fit(train);
    println!(
        "learned model, held-out loss: {:.3}",
        average_loss(&model, valid)?
    );
    println!(
        "counting model, held-out loss: {:.3}",
        average_loss(&counted, valid)?
    );
    Ok(())
}
