# Beginner's guide

[← Back to the README](../README.md) · Previous: [Using it](using-it.md) · Next: [How it works](how-it-works.md)

This page explains the idea without assuming that you know anything about machine learning.

## The problem

Programs that move a mouse usually do it in the simplest way: a straight line at a steady speed, then an instant click.
You notice it at once in a video, even if you cannot say why. It looks like a machine, because it is one.

You could bend the line and add some randomness. That helps less than you would think. A hand does not shake at random. It
speeds up, flies most of the way, slows down, notices that it is a little off, corrects, rests for a moment, and only
then presses. All of these belong together: someone who rushes the move usually presses quickly as well.

## Learning it from people

Instead of inventing rules, we looked at recordings of people using a computer, and trained a model on them. The
recordings are lists such as "at 1.203 seconds the cursor was at 412, 300". They come from
[public research datasets](datasets.md).

<p align="center"><img src="assets/compare.gif" width="900" alt="The same moves by a real person, by cursorial and as a straight line"></p>

Each dot is one frame of the screen. In the first two pictures the dots are close together at the start and the end, and
far apart in the middle. That is a hand speeding up and slowing down. The straight line has the same distance everywhere.

The model does not copy recordings. It learned what *kinds* of movements people make for a certain distance and
direction, and draws a new one every time.

## Two questions for each move

**When?** A small network answers with four times: how long until the hand starts, how long the move takes, how long it
rests before pressing, how long the button is held. It does not give the average answer. An average person who always takes
exactly 640 ms would again look like a machine. It gives a new, believable answer each time.

**Which way?** We start from a smooth, straight, textbook movement. A second network then adds everything that makes it
human: the bend, the uneven speed, the small correction at the end. It starts from pure noise and turns it, step by
step, into a believable path. Picture generators work in a similar way.

## Keys and the wheel

Typing has a rhythm too. Common letter pairs come fast, a space takes longer, a capital letter longer still. Quick typists
press the next key before they have let go of the last one, so we do that as well.

The wheel is turned in short flicks: a few notches, a pause while the finger goes back, a few more. The page does not
jump on each notch, it glides. We measured that glide in the recordings and move the page the same way.

## Better behaved than real people

Real people also get distracted, stop halfway and take detours. In a tutorial that is annoying to watch. So the tool
draws 16 paths for every move and takes the first one that a viewer would not stumble over. It is human, on a good day.

## How do we know that it works?

We kept some people completely out of the training, and compared our output with *them*. If we had tested with the people
the model learned from, it could have passed by memorising. We also compared real people with other real people. They
differ too, and that shows how close is close enough. The numbers are in [Results](results.md).

## Words you may meet

| Word | Meaning |
|---|---|
| Held-back people | people whose recordings were not used for training, only for the final test |
| Distribution | not one value but all values and how often each occurs |
| Median | the middle value: half are smaller, half are larger |
| Seed | a number that fixes the randomness, so you get the same result again |
| Dwell | resting on the target before the click |
| Notch | one click of the mouse wheel |
| MCP | a common plug between AI agents and tools |
| Selector | a short address of something on a web page, such as `#save` |
