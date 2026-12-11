# Lesson 10 of 12: Self-Attention

Queries, keys, values, and a mask that hides the future.

## What you build
Open `starter/src/attention.rs` (and the second file listed below). The functions marked `todo!` are yours: **src/attention.rs and src/autograd.rs**.
The tests in the same file describe exactly what each function must do.

```bash
cd starter
cargo test        # fails until you write the functions
```

When it is green, compare with `final/`.

## Real output of the finished lesson
```text
$ attention_demo
one attention head: 7070 numbers to learn
step     0  loss 3.399
step   500  loss 1.241
step  1000  loss 1.195
step  1500  loss 1.189
step  2000  loss 1.110
step  2500  loss 1.291
step  3000  loss 1.139
step  3500  loss 1.050
held-out loss: 1.152

what each character looks at most:
  'n' (position 9) -> ' ' (position 8), weight 0.83
  'n' (position 16) -> 'w' (position 14), weight 0.48
  't' (position 22) -> ' ' (position 21), weight 0.57
  '.' (position 30) -> 'l' (position 29), weight 0.81

kai found a ing kit avo the went e t homea aun went a to the llaud mina a nor. ruma aid, and shofixed a howed shi led ay, pip aug ee
```

## Recap
- Query asks, key answers, value is the content
- Scale, softmax, blend
- The causal mask hides the future
- One head: loss 1.15. We need more.

## Your turn
- Remove the mask. What happens to the training loss, and to the generated text?
- Print the attention row for the last letter of a sentence.
- Remove the division by the square root. What changes?
