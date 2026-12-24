# Datasets and training

[← Back to the README](../README.md) · Previous: [What didn't work](what-didnt-work.md) · See also: [References](references.md)

## The data

| | Used for | People | Licence |
|---|---|---|---|
| [Bogazici mouse dynamics](https://doi.org/10.17632/w6cxr8yc7p.2) | clicks, drags, double clicks | 19 + 5 | CC BY 4.0 |
| [AdSERP](https://doi.org/10.5281/zenodo.15236546) | mouse wheel | 44 of 47 | CC BY 4.0 |
| [KeyRecs](https://doi.org/10.5281/zenodo.7886743), free text | typing | 99 | CC BY 4.0 |

Three people of AdSERP were left out because they used the wheel fewer than 100 times.

**What we changed.** Mouse: a subset, resampled to 60 positions per second, cut into single movements, movements without a clear
aim removed; the names of open windows were only used to leave out drags in games. Wheel: gaps above 250 ms start a new
flick, above 1 s they count as reading. Keys: stretches without control keys or corrections, gaps above 2 s cut out.

Nothing of the recordings is in this repository, only the trained weights, the numbers in the docs, and the seven
movements in the comparison picture.

## Who is in which group

| | Training | Choosing | Held back |
|---|---|---|---|
| Clicks | 11 | 3 | 5 |
| Drags, double clicks | 16 | 3 | the 5 external people |
| Scrolling | 30 | 7 | 7 |
| Typing | 69 | 15 | 15 |

The 5 people held back for clicks later joined the training for drags. That is why drags were tested on different people.
If you change a model, these held-back groups are used up. Please say so when you report numbers.

## Train it yourself

A normal processor is enough: about 10 minutes for clicks, 2 for drags, a few seconds for typing and scrolling.

```bash
git clone https://github.com/jg512/cursorial-mcp && cd cursorial-mcp
uv sync --extra lab
uv run python -m cursorial.lab.fetch                                                   # about 300 MB into data/raw
uv run python -m cursorial.lab.train --flow-steps 12000 --out clicks.npz
uv run python -m cursorial.lab.train_gestures --base clicks.npz --out drags.npz --steps 4000
uv run python -m cursorial.lab.train_rhythm --base drags.npz --out motion.npz
```

Check it with the people used for choosing:

```bash
sh accept.sh motion.npz val 1
uv run python -m cursorial.lab.accept_gestures --model motion.npz
```

To use your model, replace `src/cursorial/weights/motion.npz`. `test_click_output_is_unchanged` will then fail, as it should.
