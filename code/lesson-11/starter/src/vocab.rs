//! Lesson 1: text to numbers. A model cannot read letters, so every character gets an id.

use std::collections::HashMap;

/// Maps characters to ids (and back). The ids are the characters sorted, so they are stable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vocab {
    chars: Vec<char>,
    index: HashMap<char, usize>,
}

impl Vocab {
    /// Builds a vocabulary from every distinct character in `text`.
    pub fn from_text(text: &str) -> Self {
        let mut chars: Vec<char> = text.chars().collect();
        chars.sort_unstable();
        chars.dedup();
        Self::from_chars(chars)
    }

    /// Builds a vocabulary from an explicit, already sorted list of characters.
    pub fn from_chars(chars: Vec<char>) -> Self {
        let index = chars.iter().enumerate().map(|(i, c)| (*c, i)).collect();
        Self { chars, index }
    }

    /// Number of distinct characters.
    pub fn len(&self) -> usize {
        self.chars.len()
    }

    /// True when the vocabulary has no characters.
    pub fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    /// The characters in id order.
    pub fn chars(&self) -> &[char] {
        &self.chars
    }

    /// Turns text into ids. A character the vocabulary has never seen is an error, not a guess.
    pub fn encode(&self, text: &str) -> Result<Vec<usize>, String> {
        text.chars()
            .map(|c| {
                self.index
                    .get(&c)
                    .copied()
                    .ok_or_else(|| format!("unknown character {c:?}"))
            })
            .collect()
    }

    /// Turns ids back into text. An id outside the vocabulary is an error.
    pub fn decode(&self, ids: &[usize]) -> Result<String, String> {
        ids.iter()
            .map(|&i| {
                self.chars
                    .get(i)
                    .copied()
                    .ok_or_else(|| format!("unknown id {i}"))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let v = Vocab::from_text("hello world");
        let ids = v.encode("hello").unwrap();
        assert_eq!(v.decode(&ids).unwrap(), "hello");
    }

    #[test]
    fn ids_are_sorted_characters() {
        let v = Vocab::from_text("cab");
        assert_eq!(v.chars(), &['a', 'b', 'c']);
        assert_eq!(v.encode("cab").unwrap(), vec![2, 0, 1]);
    }

    #[test]
    fn unknown_character_is_an_error() {
        let v = Vocab::from_text("ab");
        assert!(v.encode("abc").is_err());
        assert!(v.decode(&[5]).is_err());
    }
}
