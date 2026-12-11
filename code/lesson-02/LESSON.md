# Lesson 2 of 12: The Counting Model

It just counts which letter comes after which.

## What you build
Open `starter/src/bigram.rs`. The functions marked `todo!` are yours: **src/bigram.rs**.
The tests in the same file describe exactly what each function must do.

```bash
cd starter
cargo test        # fails until you write the functions
```

When it is green, compare with `final/`.

## Real output of the finished lesson
```text
$ tiny-llm
after 't' the most likely next character is "h"
after 'k' the most likely next character is "a"
after '.' the most likely next character is " "
after ',' the most likely next character is " "
greedy: kan the the the the the the the the the the the the the the t
```

## Recap
- Count which letter follows which
- Counts become chances
- Smoothing keeps every chance above zero
- Always taking the top guess gets stuck in a loop

## Your turn
- Print the chances for the letter after a space. What starts sentences?
- Change the smoothing from 1 to 0.1. What changes?
- Find a letter whose top guess is itself.
