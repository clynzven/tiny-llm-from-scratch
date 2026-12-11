use tiny_llm::{bigram::Bigram, vocab::Vocab, CORPUS};

fn main() -> Result<(), String> {
    let vocab = Vocab::from_text(CORPUS);
    let ids = vocab.encode(CORPUS)?;
    let mut model = Bigram::new(vocab.len());
    model.fit(&ids);

    // After each character, what does the model think comes next?
    for c in ['t', 'k', '.', ','] {
        let prev = vocab.encode(&c.to_string())?[0];
        let next = vocab.decode(&[model.most_likely(prev)])?;
        println!("after {c:?} the most likely next character is {next:?}");
    }

    // Greedy writing: always pick the single most likely character.
    let mut cur = vocab.encode("k")?[0];
    let mut text = String::from("k");
    for _ in 0..60 {
        cur = model.most_likely(cur);
        text.push_str(&vocab.decode(&[cur])?);
    }
    println!("greedy: {text}");
    Ok(())
}
