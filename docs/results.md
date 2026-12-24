# Results

[← Back to the README](../README.md) · Previous: [How it works](how-it-works.md) · Next: [Limits](limits.md)

## How we measured

* **By person.** Everyone in the data belongs to exactly one group: training, choosing settings, or held back. Held-back
  people were used once, after everything was fixed.
* **The gap.** For each measurement we compare the whole distribution, not only the average: the mean distance between the
  quantiles, divided by the spread of the real data (10% to 90%). 0 means the same.
* **The yardstick.** Two groups of real people also differ. Our limit is 1.5 times that difference, never below 0.05
  and never above 0.15 (clicks: 0.10).
* **Criteria first.** The limits for typing, scrolling and the new drags were [written down](results/criteria.md) before
  any of those models existed.
* The original output of every check is in [`docs/results/`](results/).

## Typing and scrolling: passed

15 people for typing and 7 for scrolling, none of them seen before.

<p align="center"><img src="assets/gaps.svg" width="760" alt="Distance to held-back people for cursorial, other real people and a constant value"></p>

| | Gap | Limit | Median, ours and real |
|---|---|---|---|
| Key press to key press | 0.061 | 0.081 | 171 / 161 ms |
| Key held | 0.044 | 0.112 | 91 / 91 ms |
| Overlap of two keys | 0.060 | 0.083 | next key goes down first in 17% / 17% |
| Between two notches | 0.067 | 0.119 | 47 / 48 ms |
| Notches per flick | 0.015 | 0.120 | 2 / 2 |
| Pause between flicks | 0.030 | 0.068 | 543 / 571 ms |

<p align="center"><img src="assets/rhythm.svg" width="820" alt="Four distributions, real and cursorial"></p>

The peaks at the right edge of the lower pictures are pauses above the limit of the comparison, counted at the edge.

Two things to know. On the people used for choosing, the key hold time **failed** (gap 0.127, limit 0.112), so its good
result here has some luck in it. And we changed how the *score* is sampled twice while looking at the choosing people: each
text is typed by a different random person, and people who scroll more count more, as in the data. The held-back people
came after that.

## Clicks: 14 of 14

5 held-back people. The click model has not changed since that test; a unit test compares its output bit by bit.

| | Gap | Limit |
|---|---|---|
| Movement time | 0.021 | 0.056 |
| Pause before the click | 0.061 | 0.100 |
| Hold | 0.099 | 0.100 |
| Start delay | 0.031 | 0.055 |
| Eight properties of the movement, mean | 0.033 | 0.055 |

The hold time only just passed. A classifier that was trained to tell our movements from real ones reaches an AUC of 0.709,
where 0.5 is guessing and 1.0 is always right. So there *is* a difference, and it can be found.

An older version, trained on another dataset and tested on 24 new people, shows how other methods compare:

| Method | Mean gap | AUC |
|---|---|---|
| Real people against each other | 0.038 | 0.532 |
| The same method as here | 0.044 | 0.692 |
| Smooth curve from a formula | 0.290 | 1.000 |
| Recurrent network, step by step | 0.356 | 0.988 |

## Double clicks: passed. Drags: two failures

1,385 drags and 1,332 double clicks of the 5 "external" people of the Bogazici dataset, never used before. Their sessions do
not say who is who, so they are scored together. 18 of 22 checks passed.

| | Gap | Limit | Median, ours and real | |
|---|---|---|---|---|
| Double click: gap | 0.075 | 0.150 | 83 / 82 ms | passed |
| Double click: second hold | 0.079 | 0.150 | 98 / 98 ms | passed |
| Drag: carrying time | 0.034 | 0.150 | 578 / 585 ms | passed |
| Drag: movement | 0.074 | 0.150 | | passed |
| Drag: press until it moves | 6.4 | 0.150 | 57 / 0 ms | **failed** |
| Drag: stop until release | 13.0 | 0.150 | 150 / 0 ms | **failed** |

The two failures count as four, because gap and median are separate checks.

Why so far off? In these recordings, 77% of the drags have the press and the first movement in the same millisecond. For the
19 other people it is 19%. That looks like a different recording setup and not like different hands. But we only
looked at this *after* the test, so it is an explanation and not a proof. On the 3 people for choosing, the two waits have
gaps within the limit, and the median of the first one is just outside.

## What a viewer sees

600 finished drags and 1,000 finished clicks, checked for things that look wrong. All passed: no jump faster than
real people make at that distance, no long stall, no path over 3 times (drags: 2 times) the straight line, every end inside
its target.

## Can you repeat it?

Yes. We downloaded the data again into an empty folder and got the same 927 files. Training the click model again
gave the same weights, up to rounding in the 16th digit. The commands are in [Datasets and training](datasets.md).
