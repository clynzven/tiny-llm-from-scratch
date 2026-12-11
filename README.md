# Tiny GPT From Scratch (Rust)

Code for the video course by ClynzVen Code Academy: build a small GPT-style language model with **no libraries at all**,
only the Rust standard library. 12 lessons, each with a `starter/` folder (blanks to fill in, tests that tell you if you got it right)
and a `final/` folder (the answer). Runs offline on a normal CPU.

| # | Level | Lesson | Folder |
|---|---|---|---|
| 1 | Beginner | Your AI Can't Read (Yet): text to numbers | [code/lesson-01](code/lesson-01) |
| 2 | Beginner | The Dumbest Model That Works: counting | [code/lesson-02](code/lesson-02) |
| 3 | Beginner | One Knob Makes It Creative: sampling and temperature | [code/lesson-03](code/lesson-03) |
| 4 | Beginner | How Wrong Is It?: loss | [code/lesson-04](code/lesson-04) |
| 5 | Beginner | It Teaches Itself: gradient descent | [code/lesson-05](code/lesson-05) |
| 6 | Beginner | Save It, Load It, Talk to It | [code/lesson-06](code/lesson-06) |
| 7 | Advanced | The 7x Loop Swap: tensors and matmul | [code/lesson-07](code/lesson-07) |
| 8 | Advanced | Gradients for Free: autograd | [code/lesson-08](code/lesson-08) |
| 9 | Advanced | Beat the Counting Machine: embeddings, MLP, Adam | [code/lesson-09](code/lesson-09) |
| 10 | Advanced | Attention, Finally: self-attention | [code/lesson-10](code/lesson-10) |
| 11 | Advanced | Your Own Tiny GPT: the transformer | [code/lesson-11](code/lesson-11) |
| 12 | Advanced | 16x Faster Answers: KV cache and int8 | [code/lesson-12](code/lesson-12) |

## Quick start
```bash
cd code/lesson-01/starter
cargo test
```
Rust 1.75 or newer is enough. Lesson 11 trains the final model (about a minute on two CPU cores): `cd code/lesson-11/final && cargo run --release -- train`.

## About the data
`data/stories.txt` in every lesson is a story corpus generated from templates by `gen_corpus.py` (original text, no copyright issues).
Because it is so predictable, the loss numbers in the videos are much lower than they would be on real-world text.

## License
MIT. See LICENSE.
