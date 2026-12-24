# Notes for coding agents

Working *with* cursorial? Read `skills/cursorial/SKILL.md` and `docs/agents.md`. This file is for working *on* it.

- Setup: `uv sync` (add `--extra lab` for training code). Run things with `uv run`.
- Tests: `uv run pytest tests/test_timing.py` alone, because it measures real time. All other files can run side by side, for example
  `uv run pytest tests/test_play.py`. Browser tests need Chrome, video tests need ffmpeg. `uvx ruff check` must be clean.
- `src/cursorial/` must run on numpy without torch. Everything that needs torch, scikit-learn or matplotlib goes to `src/cursorial/lab/`.
- The click model is frozen. `test_click_output_is_unchanged` compares it bit by bit. Do not update the hash to make a change pass.
  New random draws need their own generator, see `Mouse.__init__`.
- Never tune on held-back people. `--held-back` and `--split test` are for one final run. Write criteria down first and report failures.
- A step in `play.py` either has its effect or raises a `ValueError` that says why. Never report success without the effect.
- `play` opens localhost only. Changes that weaken this, or that aim at getting past bot detection, are not accepted.
- Never commit `data/`. Do not publish weights trained on data without a clear licence.
- Text in this repository is plain and short, with honest numbers. If a number changes, change it everywhere (README, `docs/results.md`,
  `docs/figures/make_charts.py`).
