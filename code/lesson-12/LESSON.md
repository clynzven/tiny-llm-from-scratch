# Lesson 12 of 12: Fast Local Inference

A KV cache, and int8 weights.

## What you build
Open `starter/src/infer.rs`. The functions marked `todo!` are yours: **src/infer.rs**.
The tests in the same file describe exactly what each function must do.

```bash
cd starter
cargo test        # fails until you write the functions
```

When it is green, compare with `final/`.

## Real output of the finished lesson
```text
$ bench_infer
generating 400 characters
way to run it                       seconds   chars/sec
training code (tape)                  0.194        2064
plain code, no cache                  0.192        2083
KV cache, float32                     0.012       34460
KV cache, int8                        0.013       30189

weights: float32 108800 bytes, int8 37376 bytes
held-out loss: float32 0.1630, int8 0.1633
```

```text
$ tiny-llm generate "kai found a " 0.7 140
kai found a green drum near the garden. nori came by, sang, and said, "can i see bell in the barn lived sela. sela found a old seed near the hill. tavo
```

## Recap
- KV cache: about 16x faster
- int8: 3x smaller, loss 0.1630 → 0.1633
- int8 was not faster at this size
- You built a GPT, from scratch

## Your turn
- Quantize the embeddings too. What does it do to the loss?
- Train longer, or add layers. How low can the loss go?
- Train on your own text, and chat with it.
