# Lesson 11 of 12: The Tiny Gpt

Layer norm, many heads, an MLP, and a residual stream.

## What you build
Open `starter/src/transformer.rs`. The functions marked `todo!` are yours: **src/transformer.rs**.
The tests in the same file describe exactly what each function must do.

```bash
cd starter
cargo test        # fails until you write the functions
```

When it is green, compare with `final/`.

## Real output of the finished lesson
```text
$ tiny-llm train 6000
tiny GPT: 27200 numbers to learn
step     0  loss 3.557
step   500  loss 0.574
step  1000  loss 0.482
step  1500  loss 0.384
step  2000  loss 0.344
step  2500  loss 0.326
step  3000  loss 0.367
step  3500  loss 0.281
step  4000  loss 0.356
step  4500  loss 0.365
step  5000  loss 0.311
step  5500  loss 0.324
held-out loss: 0.163
saved model.ckpt
```

```text
$ tiny-llm generate "kai found a " 0.7 140
kai found a green drum near the garden. nori danced and said, "what a blue lantern!"
in the barn lived sela. sela found a shiny robot near the beach. se
```

```text
$ printf 'mina made a \n\n' | tiny-llm chat
type a few words and press Enter (empty line to quit)
you> bot> mina made a old robot in the garden. then kai ran to the market and showed it to kai. kai clapped and said, "wha
you>
```

## Recap
- Layer norm, heads, MLP, residual
- Two blocks: 27,200 numbers
- Held-out loss 0.163
- Real sentences, from a 100 KB model

## Your turn
- Train with 1 layer and with 4. Compare the loss and the time.
- Change the temperature in generate. Find your favourite.
- Write your own 10 stories and add them to the corpus.
