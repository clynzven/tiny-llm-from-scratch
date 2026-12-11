//! Lesson 6: save the learned numbers to a file and load them back, safely.
#![allow(unused_variables)]

use crate::{bigram_sgd::BigramSgd, vocab::Vocab};
use std::{fmt, fs, io, path::Path};

const MAGIC: &[u8; 6] = b"TLLM1\n";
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
    todo!("lesson 6: write `save`; the tests in this file show what it must do")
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
    todo!("lesson 6: write `load`; the tests in this file show what it must do")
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
    fn missing_file_is_an_io_error() {
        assert!(matches!(
            load(Path::new("/definitely/not/here.ckpt")),
            Err(CheckpointError::Io(_))
        ));
    }
}
