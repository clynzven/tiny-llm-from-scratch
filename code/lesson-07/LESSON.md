# Lesson 7 of 12: Tensors And Matmul

Matrix multiplication, and why loop order makes it seven times faster.

## What you build
Open `starter/src/tensor.rs`. The functions marked `todo!` are yours: **src/tensor.rs**.
The tests in the same file describe exactly what each function must do.

```bash
cd starter
cargo test        # fails until you write the functions
```

When it is green, compare with `final/`.

## Real output of the finished lesson
```text
$ bench_matmul
384x384 matmul
naive (i, j, k): 44.931444ms
reordered (i, k, j): 5.888227ms
speed-up: 7.6x, biggest difference between results: 0.0e0
```

## Recap
- A tensor is a grid with a shape
- Shape mismatches are errors
- Same maths, different loop order: 7.6x faster
- Memory layout matters as much as the algorithm

## Your turn
- Make the matrices 768 wide. Does the gap grow?
- Add a method that multiplies two tensors and adds a row of bias.
- Write a test that multiplying by the identity changes nothing.
