use std::{
    io::{self, BufRead, Write},
    path::Path,
};
use tiny_llm::{
    checkpoint,
    infer::InferModel,
    lm::eval_loss,
    loss::split,
    rng::Rng,
    transformer::{Config, Gpt},
    vocab::Vocab,
    CORPUS,
};

const MODEL_FILE: &str = "model.ckpt";
const USAGE: &str =
    "usage:\n  tiny-llm train [steps]\n  tiny-llm generate <prompt> [temperature] [length]\n  tiny-llm chat";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(message) = run(&args) {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
}

fn parse<T: std::str::FromStr>(arg: Option<&String>, name: &str, default: T) -> Result<T, String>
where
    T::Err: std::fmt::Display,
{
    match arg {
        Some(s) => s.parse::<T>().map_err(|e| format!("{name}: {e}")),
        None => Ok(default),
    }
}

fn run(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("train") => train(parse(args.get(1), "steps", 6000usize)?),
        Some("generate") => {
            let prompt = args.get(1).ok_or("generate needs a prompt")?;
            let temperature = parse(args.get(2), "temperature", 0.8f32)?;
            let length = parse(args.get(3), "length", 120usize)?;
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
    let config = Config {
        vocab: vocab.len(),
        ctx: 32,
        dim: 32,
        heads: 2,
        layers: 2,
    };
    let mut rng = Rng::new(1);
    let mut model = Gpt::new(config, &mut rng).map_err(|e| e.to_string())?;
    println!("tiny GPT: {} numbers to learn", model.param_count());
    model
        .train(train, steps, 8, 0.004, &mut rng, |step, loss| {
            if step % 500 == 0 {
                println!("step {step:>5}  loss {loss:.3}");
            }
        })
        .map_err(|e| e.to_string())?;
    println!(
        "held-out loss: {:.3}",
        eval_loss(&model, valid, 400).map_err(|e| e.to_string())?
    );
    checkpoint::save_gpt(Path::new(MODEL_FILE), &vocab, &model).map_err(|e| e.to_string())?;
    println!("saved {MODEL_FILE}");
    Ok(())
}

/// Continues `prompt` with the saved model. Only the last 32 characters of the prompt are used.
fn complete(prompt: &str, temperature: f32, length: usize) -> Result<String, String> {
    let (vocab, model) = checkpoint::load_gpt(Path::new(MODEL_FILE))
        .map_err(|e| format!("{e} (run `train` first)"))?;
    let ids = vocab.encode(prompt)?;
    if ids.is_empty() {
        return Err("the prompt is empty".into());
    }
    let mut rng = Rng::new(42);
    // The KV cache and int8 weights from lesson 12 make every character cheap.
    let fast = InferModel::from_gpt(&model, true);
    let out = fast
        .generate(&ids, length, temperature, &mut rng)
        .map_err(|e| e.to_string())?;
    Ok(format!("{prompt}{}", vocab.decode(&out[ids.len()..])?))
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
