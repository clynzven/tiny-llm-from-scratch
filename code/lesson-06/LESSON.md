# Lesson 6 of 12: Save, Load And Chat

A file format, a safe loader, and a terminal chat.

## What you build
Open `starter/src/checkpoint.rs`. The functions marked `todo!` are yours: **src/checkpoint.rs**.
The tests in the same file describe exactly what each function must do.

```bash
cd starter
cargo test        # fails until you write the functions
```

When it is green, compare with `final/`.

## Real output of the finished lesson
```text
$ tiny-llm train 3000
step     0  loss 3.401
step   500  loss 2.142
step  1000  loss 2.083
step  1500  loss 2.123
step  2000  loss 2.037
step  2500  loss 1.836
held-out loss: 1.974
saved model.ckpt
```

```text
$ tiny-llm generate "kai found a " 0.7 90
kai found a ithithe. te t an ixe. kaid the bowed. theeernt t wheanthen ma fowha lanthenari ba a santhe
```

```text
$ printf 'mina made a \n\n' | tiny-llm chat
type a few words and press Enter (empty line to quit)
you> bot> mina made a ithorn lanait an ho llain smen boweerithellunt t whed then la d wha lanthendan ba a santhe the nd!"w
you>
```

```text
$ tiny-llm generate ""
error: the prompt is empty
```

## Recap
- A checkpoint = magic bytes + vocabulary + numbers
- Always the same byte order
- Loading checks every size
- One letter of memory means babbling

## Your turn
- Open model.ckpt in a hex viewer. Find the magic bytes.
- Change one byte and load it. What error do you get?
- Add a version number to the header.
