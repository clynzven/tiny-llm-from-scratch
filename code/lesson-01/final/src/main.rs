use tiny_llm::{vocab::Vocab, CORPUS};

fn main() -> Result<(), String> {
    let vocab = Vocab::from_text(CORPUS);
    println!(
        "corpus: {} characters, vocabulary: {} symbols",
        CORPUS.chars().count(),
        vocab.len()
    );
    let ids = vocab.encode("kai had a kite.")?;
    println!("encode -> {ids:?}");
    println!("decode -> {:?}", vocab.decode(&ids)?);
    Ok(())
}
