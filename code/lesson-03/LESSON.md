# Lesson 3 of 12: Sampling And Temperature

Roll weighted dice, and turn the temperature.

## What you build
Open `starter/src/sampling.rs`. The functions marked `todo!` are yours: **src/sampling.rs**.
The tests in the same file describe exactly what each function must do.

```bash
cd starter
cargo test        # fails until you write the functions
```

When it is green, compare with `final/`.

## Real output of the finished lesson
```text
$ tiny-llm
temperature 0.5: kand, t san ke an ixe t la thela sthen. sed the t whe sthed sa hey, an 
temperature 1: karnthid folat an. wed, he pino blumesend smoto t wn. lumen ka d wh.
la
temperature 1.5: kastost idamave naixedamaidarit blumeteringhoto t wnandorit id d!y, "ca
```

## Recap
- Sampling rolls weighted dice
- Temperature sharpens or flattens the chances
- Low is safe. High is wild.
- Bad temperatures are an error

## Your turn
- Run with seed 7 instead of 42. Does the text change?
- Try temperature 0.1 and 5. Describe each.
- Make the model write exactly 200 letters.
