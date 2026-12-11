# Lesson 8 of 12: Automatic Gradients

Record every operation on a tape, then run it backwards.

## What you build
Open `starter/src/autograd.rs`. The functions marked `todo!` are yours: **src/autograd.rs**.
The tests in the same file describe exactly what each function must do.

```bash
cd starter
cargo test        # fails until you write the functions
```

When it is green, compare with `final/`.

## Real output of the finished lesson
```text
$ gradcheck
checked 79 numbers in 4 parameters
largest relative error: 2.01e-3
gradients are correct
```

## Recap
- A tape records the forward pass
- Each operation has a small backward rule
- backward walks the tape in reverse
- The gradient check proves it

## Your turn
- Add a new operation, like multiplying by a constant, with its backward rule and a check.
- Break one backward rule on purpose. How big is the error?
- Print the gradient of the first embedding row.
