# Lesson 5 of 12: Learning By Nudging

Nudge every number a tiny bit, thousands of times.

## What you build
Open `starter/src/bigram_sgd.rs`. The functions marked `todo!` are yours: **src/bigram_sgd.rs**.
The tests in the same file describe exactly what each function must do.

```bash
cd starter
cargo test        # fails until you write the functions
```

When it is green, compare with `final/`.

## Real output of the finished lesson
```text
$ tiny-llm
step    0  loss 3.401
step  250  loss 2.236
step  500  loss 2.142
step  750  loss 2.157
step 1000  loss 2.083
step 1250  loss 2.023
step 1500  loss 2.123
step 1750  loss 1.905
learned model, held-out loss: 1.989
counting model, held-out loss: 1.959
```

## Recap
- Gradient descent: nudge every number downhill
- Gradient = chance minus one for the right letter
- Learning rate sets the step size
- Learning matched counting: 1.99 vs 1.96

## Your turn
- Try learning rates 0.1 and 20. What happens to the loss?
- Train for 100 steps and for 10000. When does it stop improving?
- Print the learned chances after t. Compare with counting.
