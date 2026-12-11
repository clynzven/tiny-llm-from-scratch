use std::{
    io::{self, BufRead, Write},
    path::Path,
};
use tiny_llm::{
    bigram_sgd::BigramSgd,
    checkpoint,
    loss::{average_loss, split},
    rng::Rng,
    sampling::generate,
    vocab::Vocab,
    CORPUS,
};

const MODEL_FILE: &str = "model.ckpt";
const USAGE: &str = "usage:\n  tiny-llm train [steps]\n  tiny-llm generate <prompt> [temperature] [length]\n  tiny-llm chat";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(message) = run(&args) {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
}

fn run(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("train") => train(
            args.get(1)
                .map(|s| s.parse::<usize>().map_err(|e| format!("steps: {e}")))
                .transpose()?
                .unwrap_or(3000),
        ),
        Some("generate") => {
            let prompt = args.get(1).ok_or("generate needs a prompt")?;
            let temperature = args
                .get(2)
                .map(|s| s.parse::<f32>().map_err(|e| format!("temperature: {e}")))
                .transpose()?
                .unwrap_or(0.8);
            let length = args
                .get(3)
                .map(|s| s.parse::<usize>().map_err(|e| format!("length: {e}")))
                .transpose()?
                .unwrap_or(120);
            println!("{}", complete(prompt, temperature, length)?);
            Ok(())
        }
        Some("chat") => chat(),
        _ => Err(USAGE.to_string()),
    }
}

fn train(steps: usize) -> Result<(), String> {
    let vocab = Vocab::from_text(CORPUS);
    let ids = vocab.encode(CORPUS)?;
    let (train, valid) = split(&ids, 0.9);
    let mut model = BigramSgd::new(vocab.len());
    let mut rng = Rng::new(1);
    model.train(train, steps, 256, 2.0, &mut rng, |step, loss| {
        if step % 500 == 0 {
            println!("step {step:>5}  loss {loss:.3}");
        }
    });
    println!("held-out loss: {:.3}", average_loss(&model, valid)?);
    checkpoint::save(Path::new(MODEL_FILE), &vocab, &model).map_err(|e| e.to_string())?;
    println!("saved {MODEL_FILE}");
    Ok(())
}

/// Continues `prompt` using the saved model. Only the last character of the prompt matters to a bigram model.
fn complete(prompt: &str, temperature: f32, length: usize) -> Result<String, String> {
    let (vocab, model) =
        checkpoint::load(Path::new(MODEL_FILE)).map_err(|e| format!("{e} (run `train` first)"))?;
    let ids = vocab.encode(prompt)?;
    let last = *ids.last().ok_or("the prompt is empty")?;
    let mut rng = Rng::new(42);
    let out = generate(&model, last, length, temperature, &mut rng)?;
    Ok(format!("{prompt}{}", vocab.decode(&out[1..])?))
}

fn chat() -> Result<(), String> {
    println!("type a few words and press Enter (empty line to quit)");
    let stdin = io::stdin();
    loop {
        print!("you> ");
        io::stdout().flush().map_err(|e| e.to_string())?;
        let mut line = String::new();
        if stdin
            .lock()
            .read_line(&mut line)
            .map_err(|e| e.to_string())?
            == 0
        {
            break;
        }
        let prompt = line.trim_end_matches(['\n', '\r']);
        if prompt.is_empty() {
            break;
        }
        match complete(prompt, 0.8, 100) {
            Ok(text) => println!("bot> {text}"),
            Err(e) => println!("bot> (cannot answer: {e})"),
        }
    }
    Ok(())
}
