//! Lesson 6: save the learned numbers to a file and load them back, safely.

use crate::{
    bigram_sgd::BigramSgd,
    tensor::Tensor,
    transformer::{shapes, Config, Gpt},
    vocab::Vocab,
};
use std::{fmt, fs, io, path::Path};

const MAGIC: &[u8; 6] = b"TLLM1\n";
const MAGIC_GPT: &[u8; 6] = b"TLLM2\n";
/// A loaded file may not claim a bigger vocabulary than this: it stops a corrupt header from asking for gigabytes.
const MAX_VOCAB: usize = 4096;

/// Everything that can go wrong while saving or loading.
#[derive(Debug)]
pub enum CheckpointError {
    /// The file system said no.
    Io(io::Error),
    /// The file is not a valid checkpoint.
    Format(String),
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "file error: {e}"),
            Self::Format(m) => write!(f, "bad checkpoint: {m}"),
        }
    }
}

impl std::error::Error for CheckpointError {}

impl From<io::Error> for CheckpointError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

/// Writes the vocabulary and the learned table to `path`.
pub fn save(path: &Path, vocab: &Vocab, model: &BigramSgd) -> Result<(), CheckpointError> {
    let mut bytes = MAGIC.to_vec();
    bytes.extend((vocab.len() as u32).to_le_bytes());
    for c in vocab.chars() {
        bytes.extend((*c as u32).to_le_bytes());
    }
    for x in &model.logits {
        bytes.extend(x.to_le_bytes());
    }
    fs::write(path, bytes)?;
    Ok(())
}

fn take<'a>(bytes: &'a [u8], at: &mut usize, n: usize) -> Result<&'a [u8], CheckpointError> {
    let end = at
        .checked_add(n)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| CheckpointError::Format("file is too short".into()))?;
    let slice = &bytes[*at..end];
    *at = end;
    Ok(slice)
}

/// Reads a file written by [`save`], checking every size before trusting it.
pub fn load(path: &Path) -> Result<(Vocab, BigramSgd), CheckpointError> {
    let bytes = fs::read(path)?;
    let mut at = 0;
    if take(&bytes, &mut at, MAGIC.len())? != MAGIC {
        return Err(CheckpointError::Format("not a tiny-llm file".into()));
    }
    let n = u32::from_le_bytes(
        take(&bytes, &mut at, 4)?
            .try_into()
            .map_err(|_| CheckpointError::Format("header".into()))?,
    ) as usize;
    if n == 0 || n > MAX_VOCAB {
        return Err(CheckpointError::Format(format!(
            "vocabulary size {n} is not allowed"
        )));
    }
    let mut chars = Vec::with_capacity(n);
    for _ in 0..n {
        let code = u32::from_le_bytes(
            take(&bytes, &mut at, 4)?
                .try_into()
                .map_err(|_| CheckpointError::Format("char".into()))?,
        );
        chars
            .push(char::from_u32(code).ok_or_else(|| {
                CheckpointError::Format(format!("invalid character code {code}"))
            })?);
    }
    let raw = take(&bytes, &mut at, n * n * 4)?;
    if at != bytes.len() {
        return Err(CheckpointError::Format("extra bytes at the end".into()));
    }
    let logits = raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let model = BigramSgd::from_logits(n, logits).map_err(CheckpointError::Format)?;
    Ok((Vocab::from_chars(chars), model))
}

/// Writes a GPT and its vocabulary to `path`.
pub fn save_gpt(path: &Path, vocab: &Vocab, model: &Gpt) -> Result<(), CheckpointError> {
    let c = model.config;
    let mut bytes = MAGIC_GPT.to_vec();
    for n in [c.vocab, c.ctx, c.dim, c.heads, c.layers] {
        bytes.extend((n as u32).to_le_bytes());
    }
    for ch in vocab.chars() {
        bytes.extend((*ch as u32).to_le_bytes());
    }
    for p in &model.params {
        for x in &p.data {
            bytes.extend(x.to_le_bytes());
        }
    }
    fs::write(path, bytes)?;
    Ok(())
}

fn read_u32(bytes: &[u8], at: &mut usize) -> Result<u32, CheckpointError> {
    let raw = take(bytes, at, 4)?;
    Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
}

/// Reads a file written by [`save_gpt`]. Every size is checked against sane limits before any memory is reserved.
pub fn load_gpt(path: &Path) -> Result<(Vocab, Gpt), CheckpointError> {
    let bytes = fs::read(path)?;
    let mut at = 0;
    if take(&bytes, &mut at, MAGIC_GPT.len())? != MAGIC_GPT {
        return Err(CheckpointError::Format("not a tiny-llm GPT file".into()));
    }
    let mut sizes = [0usize; 5];
    for (slot, limit) in sizes.iter_mut().zip([MAX_VOCAB, 1024, 1024, 64, 32]) {
        let n = read_u32(&bytes, &mut at)? as usize;
        if n == 0 || n > limit {
            return Err(CheckpointError::Format(format!("size {n} is not allowed")));
        }
        *slot = n;
    }
    let config = Config {
        vocab: sizes[0],
        ctx: sizes[1],
        dim: sizes[2],
        heads: sizes[3],
        layers: sizes[4],
    };
    config
        .validate()
        .map_err(|e| CheckpointError::Format(e.to_string()))?;
    let mut chars = Vec::with_capacity(config.vocab);
    for _ in 0..config.vocab {
        let code = read_u32(&bytes, &mut at)?;
        chars
            .push(char::from_u32(code).ok_or_else(|| {
                CheckpointError::Format(format!("invalid character code {code}"))
            })?);
    }
    let layout = shapes(&config);
    let floats = layout.iter().try_fold(0usize, |sum, (r, c)| {
        r.checked_mul(*c).and_then(|n| sum.checked_add(n))
    });
    let floats = floats.ok_or_else(|| CheckpointError::Format("model is too large".into()))?;
    let raw = take(
        &bytes,
        &mut at,
        floats
            .checked_mul(4)
            .ok_or_else(|| CheckpointError::Format("model is too large".into()))?,
    )?;
    if at != bytes.len() {
        return Err(CheckpointError::Format("extra bytes at the end".into()));
    }
    let mut numbers = raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    let mut params = Vec::with_capacity(layout.len());
    for (r, c) in layout {
        let data: Vec<f32> = numbers.by_ref().take(r * c).collect();
        params.push(
            Tensor::from_vec(r, c, data).map_err(|e| CheckpointError::Format(e.to_string()))?,
        );
    }
    let model =
        Gpt::from_params(config, params).map_err(|e| CheckpointError::Format(e.to_string()))?;
    Ok((Vocab::from_chars(chars), model))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::NextToken;

    fn temp(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("tiny-llm-test-{}-{name}", std::process::id()))
    }

    #[test]
    fn save_then_load_gives_the_same_model() {
        let vocab = Vocab::from_text("abc");
        let mut model = BigramSgd::new(3);
        model.logits[4] = 1.5;
        let path = temp("roundtrip");
        save(&path, &vocab, &model).unwrap();
        let (v2, m2) = load(&path).unwrap();
        assert_eq!(v2, vocab);
        assert_eq!(m2.logits, model.logits);
        assert_eq!(m2.vocab_size(), 3);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn rejects_garbage_and_truncation() {
        let path = temp("garbage");
        std::fs::write(&path, b"not a model").unwrap();
        assert!(matches!(load(&path), Err(CheckpointError::Format(_))));
        let vocab = Vocab::from_text("ab");
        save(&path, &vocab, &BigramSgd::new(2)).unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        bytes.truncate(bytes.len() - 3);
        std::fs::write(&path, bytes).unwrap();
        assert!(load(&path).is_err());
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn a_huge_vocabulary_claim_is_refused() {
        let path = temp("huge");
        let mut bytes = MAGIC.to_vec();
        bytes.extend(u32::MAX.to_le_bytes());
        std::fs::write(&path, bytes).unwrap();
        assert!(matches!(load(&path), Err(CheckpointError::Format(_))));
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn gpt_round_trip_and_rejections() {
        let vocab = Vocab::from_text("abcde");
        let cfg = Config {
            vocab: 5,
            ctx: 4,
            dim: 4,
            heads: 2,
            layers: 1,
        };
        let model = Gpt::new(cfg, &mut crate::rng::Rng::new(1)).unwrap();
        let path = temp("gpt");
        save_gpt(&path, &vocab, &model).unwrap();
        let (v2, m2) = load_gpt(&path).unwrap();
        assert_eq!(v2, vocab);
        assert_eq!(m2.config, cfg);
        assert_eq!(m2.params, model.params);
        let mut bytes = std::fs::read(&path).unwrap();
        bytes.truncate(bytes.len() - 4);
        std::fs::write(&path, &bytes).unwrap();
        assert!(load_gpt(&path).is_err());
        let mut huge = MAGIC_GPT.to_vec();
        huge.extend(u32::MAX.to_le_bytes());
        std::fs::write(&path, huge).unwrap();
        assert!(matches!(load_gpt(&path), Err(CheckpointError::Format(_))));
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn damaged_gpt_files_never_panic() {
        let vocab = Vocab::from_text("abcde");
        let cfg = Config {
            vocab: 5,
            ctx: 4,
            dim: 4,
            heads: 2,
            layers: 1,
        };
        let model = Gpt::new(cfg, &mut crate::rng::Rng::new(1)).unwrap();
        let path = temp("fuzz");
        save_gpt(&path, &vocab, &model).unwrap();
        let good = std::fs::read(&path).unwrap();
        // Every possible cut: shorter files must be refused, not crash.
        for cut in 0..good.len() {
            std::fs::write(&path, &good[..cut]).unwrap();
            assert!(
                load_gpt(&path).is_err(),
                "a file cut at {cut} bytes was accepted"
            );
        }
        // Damage each header byte in turn: whatever happens, it must be a clean Ok or Err.
        for i in 0..80 {
            for value in [0x00, 0x7F, 0xFF] {
                let mut bad = good.clone();
                bad[i] = value;
                std::fs::write(&path, &bad).unwrap();
                let _ = load_gpt(&path);
            }
        }
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn missing_file_is_an_io_error() {
        assert!(matches!(
            load(Path::new("/definitely/not/here.ckpt")),
            Err(CheckpointError::Io(_))
        ));
    }
}
