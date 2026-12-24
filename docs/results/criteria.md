# Pass criteria for scrolling, typing and the retrained drags

Written on 2026-12-24, **before** any model below was trained or any held-back person was looked at. Not changed afterwards.

`gap()` is the mean distance between the quantiles of two distributions, divided by the real 10-90% spread. "Floor" is the same number
between two disjoint random groups of real training people, each as large as the scored group (mean of 20 draws).
"Limit" is `max(0.05, 1.5 x floor)`, never above 0.15.

| | Data | Training | Choosing | Held back, used once |
|---|---|---|---|---|
| Scrolling | AdSERP, people with 100+ wheel events | the rest | 7 people | 7 people |
| Typing | KeyRecs free text | the rest | 15 people | 15 people |
| Drags, double clicks | Bogazici | 16 people (11 + the 5 already spent on click tests) | 3 people | sessions of the 5 "external" people, pooled, never used before |

1. Typing: gap for press-to-press interval, hold time and overlap of neighbouring keys within the limit; medians within 15%.
2. Scrolling: gap for the time between notches inside a flick, notches per flick and the pause between flicks within the limit; medians within 15%.
3. Both must beat a steady rhythm (one constant value) by at least 3x on the mean gap.
4. Drags: gap for the three timings and the mean motion gap within the limit; medians within 20%.
5. Double clicks: gap for both timings within the limit; medians within 15%.
6. The click model does not change by a single bit (hash test), and all older tests pass.

Held-back people are scored without knowing their habits (random training person), because the external sessions do not say who is who.
Whatever fails stays in the documentation as a failure.
