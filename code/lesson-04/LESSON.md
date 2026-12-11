# Lesson 4 of 12: How Wrong Is It

One number: the loss.

## What you build
Open `starter/src/loss.rs`. The functions marked `todo!` are yours: **src/loss.rs**.
The tests in the same file describe exactly what each function must do.

```bash
cd starter
cargo test        # fails until you write the functions
```

When it is green, compare with `final/`.

## Real output of the finished lesson
```text
$ tiny-llm
pure guessing:  loss 3.401  (perplexity 30.0)
counting model: loss 1.959  (perplexity 7.1)
```

## Recap
- Surprise = minus log of the chance on the real letter
- Loss = average surprise
- Perplexity = loss, made friendly
- Measure on held-out text

## Your turn
- Change the split to 50 percent. Does the loss move?
- Compute the loss for a model that always says the same letter.
- What loss would a perfect model get?
