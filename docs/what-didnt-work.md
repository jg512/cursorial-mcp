# What didn't work

[← Back to the README](../README.md) · Previous: [Limits](limits.md) · Next: [Datasets and training](datasets.md)

**A formula.** The smoothest curve from A to B, with real timing. The timing was fine and the movement was not: a
classifier told it from real people every time. People do not make smooth curves.

**Drawing the path step by step.** A recurrent network that predicts the next position from the last ones. Small errors add
up, and it drifted. Its mean gap (0.356) was worse than that of the formula (0.290). Drawing the whole path at once
solved it.

**Mixing two mouse datasets.** We hoped that more people would help. The mixed model failed one of our timing checks for
one of the two groups. The second dataset also has no stated licence, so a model trained on it could not be published.
The shipped model uses one source.

**Being too human.** The first version that passed all statistics still looked bad. About one move in eight stalled or
hesitated, because real people do that. That is where the choice of 1 out of 16 paths comes from.

**Trusting the page.** Checking a button's position and then pressing is not enough. Pages move: a banner loads, a header sticks
to the top, a card slides under the cursor. We now check right before the press, and a guard in the page checks once more.

**Datasets we could not use.** [Balabit](https://github.com/balabit/Mouse-Dynamics-Challenge) states no licence. GUIDÆTA is
marked non-commercial on its download page. A large set of free mouse movements had positions but no buttons, and
another one with buttons had no drags.
