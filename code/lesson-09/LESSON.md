# Lesson 9 of 12: Embeddings, Mlp, Adam

Embeddings, a hidden layer, and the Adam optimizer.

## What you build
Open `starter/src/mlp.rs` (and the second file listed below). The functions marked `todo!` are yours: **src/mlp.rs and src/optim.rs**.
The tests in the same file describe exactly what each function must do.

```bash
cd starter
cargo test        # fails until you write the functions
```

When it is green, compare with `final/`.

## Real output of the finished lesson
```text
$ train_mlp
counting model held-out loss: 1.959
MLP: 10686 numbers to learn
step     0  loss 3.432
step   500  loss 0.391
step  1000  loss 0.295
step  1500  loss 0.274
step  2000  loss 0.175
step  2500  loss 0.216
step  3000  loss 0.292
step  3500  loss 0.244
MLP held-out loss: 0.238

kai found a blue map in the beach lived sela. sela came by, danced, and said, "can i see it?"
one day, tavo and nori went to the hill. when the sun went
```

## Recap
- Embeddings: a learned vector per letter
- A window gives context
- Adam: a step size per number
- Held-out loss 0.24 vs 1.96 for counting

## Your turn
- Change the window from 8 to 2. What happens to the loss?
- Try a hidden layer of 16 and 256.
- Replace Adam with plain gradient descent. Compare.
