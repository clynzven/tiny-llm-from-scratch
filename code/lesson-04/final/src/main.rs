use tiny_llm::{
    bigram::Bigram,
    loss::{average_loss, perplexity, split},
    vocab::Vocab,
    CORPUS,
};

fn main() -> Result<(), String> {
    let vocab = Vocab::from_text(CORPUS);
    let ids = vocab.encode(CORPUS)?;
    let (train, valid) = split(&ids, 0.9);

    let mut model = Bigram::new(vocab.len());
    model.fit(train);

    let guess = (vocab.len() as f32).ln();
    let loss = average_loss(&model, valid)?;
    println!(
        "pure guessing:  loss {guess:.3}  (perplexity {:.1})",
        perplexity(guess)
    );
    println!(
        "counting model: loss {loss:.3}  (perplexity {:.1})",
        perplexity(loss)
    );
    Ok(())
}
