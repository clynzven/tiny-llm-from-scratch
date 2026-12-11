# Lesson 1 of 12: Text To Numbers

It only knows numbers. So we give every letter one.

## What you build
Open `starter/src/vocab.rs`. The functions marked `todo!` are yours: **src/vocab.rs**.
The tests in the same file describe exactly what each function must do.

```bash
cd starter
cargo test        # fails until you write the functions
```

When it is green, compare with `final/`.

## Real output of the finished lesson
```text
$ tiny-llm
corpus: 51595 characters, vocabulary: 30 symbols
encode -> [16, 7, 15, 1, 14, 7, 10, 1, 7, 1, 16, 15, 24, 11, 5]
decode -> "kai had a kite."
```

## Recap
- A model only understands numbers
- A vocabulary gives each letter an id
- encode: text to ids. decode: ids to text
- Unknown letters are an error

## Your turn
- Add a new letter to the story file and watch the vocabulary grow
- Encode your own name. Does it decode back?
- Try a letter that is not in the vocabulary. Read the error.
