# How it works

[← Back to the README](../README.md) · Previous: [Beginner's guide](beginners-guide.md) · Next: [Results](results.md)

<p align="center"><img src="assets/models.svg" width="860" alt="The three models: click, drag and double click, typing and scrolling"></p>

## Clicks

**Timing** ([`core.py`](../src/cursorial/core.py), `Model.timing`). A mixture density network with two hidden layers of 64
and 8 Gaussians. Input: log distance, direction and one habit. Output: a joint distribution over the logs of movement
time, pause before the click, hold time and start delay. Some clicks happen while the hand is still moving, so a pause of
zero is drawn separately.

**Habits.** Each training person has four offsets, one per time, and four numbers for how regular they are. A `Mouse` takes
40% of one person's habits, plus the style, and keeps them.

**Path** (`Model.paths`). Every recorded path is resampled to 64 points and turned so that it runs from (0, 0) to (1, 0). We
subtract a minimum-jerk curve, the smoothest way to get from A to B, and keep 24 principal components of what is left. A
flow matching network (4 residual blocks, width 256, conditioned on distance, direction, habit and duration) turns
noise into these 24 numbers in 24 steps. The whole path is drawn at once, so there is no step-by-step error that could
grow. Both ends are then corrected to be exact.

**Target size.** The data does not contain it. Small targets get extra time by Fitts's law with a textbook value of 100 ms
per bit. This is a rule and not learned.

**Choosing** (`Mouse._pick`). Of 16 paths, the first is used that does not stall for long, has no more than three clear
speed peaks, is never faster than real people at that distance, makes no big detour, does not swing far back and stays
in the window. If none passes, the least bad one is used. This makes the cursor straighter than real people, on purpose.

## Drags and double clicks

A drag has three times: from the press to the first movement, the carrying, and from the last movement to letting go. A
double click has a gap and a second hold. Each group is a typical value at that distance, plus a person's habit, plus a
mixture of six Gaussians. Carrying has its own flow network, because people move differently while they hold something.

## Typing

[`rhythm.py`](../src/cursorial/rhythm.py). The log of the time between two key presses is the sum of

* a typical value for the two kinds of keys (letter, capital, digit, space, punctuation, backspace),
* a correction for the exact letter pair, pulled towards zero for rare pairs,
* the person's speed,
* a random part from a table of 41 quantiles, scaled by how regular the person is.

The random parts of neighbouring keys are linked, so a slow stretch can last for a few keys. Hold times work the same way.
When a hold lasts longer than the gap, the next key goes down first, as with real typists. Pauses are cut at 700 ms.

## Scrolling

People turn the wheel in flicks. We draw how many notches a flick has, the times between them, and the pause until the
next flick. One notch moves the page by about 100 px. The page follows each notch along a curve we measured from 3,041
single notches: slow, fast, slow, done after about 0.2 s. Pauses are cut at 900 ms.

The browser gets real wheel events. If the cursor happens to be over a box that would take the wheel for itself, the page
is moved directly instead.

## Doing it live

[`play.py`](../src/cursorial/play.py) runs the steps in Chrome through Playwright.

* 45 ms before each press it asks the page what is under the cursor. If that is not the wanted element, it aims again, up to
  three times. A small guard inside the page stops a press that would still land on something else.
* Sliders are read back after the drag. A mouse lands within a pixel or two, and arrow keys do the rest on fine sliders.
* Every request that would lead a page away from localhost is stopped.
* For videos it saves the page pictures from Chrome and draws the cursor in afterwards, frame by frame. So the movement
  stays smooth even when the computer is busy.

Presses come about 15 ms later than planned (median), and 30 ms at most in our tests on a quiet computer.
