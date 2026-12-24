# Limits

[← Back to the README](../README.md) · Previous: [Results](results.md) · Next: [What didn't work](what-didnt-work.md)

**Few people.** Clicks were learned from 11 people, drags from 16, scrolling from 30, typing from 69. All of them took part in
research projects. Older people, children, people with a tremor and touchpad users may move very differently.

**Drags.** The waits right after pressing and right before letting go failed the test on new people, see
[Results](results.md). How long a drag takes also depends on what is dragged, and the data does not say. Drags in
games were left out.

**Target size is a rule.** The mouse data does not say how big the buttons were, so small targets get extra time by a formula.

**No blind test.** We compare numbers. Nobody has asked viewers yet whether they can tell the difference.

**It can be told apart.** A trained classifier finds our movements more often than by guessing (AUC 0.709). The finished
cursor is also straighter than a real one, on purpose. Do not rely on it to pass for a person. It is not made for that.

**Typing.** Learned from free English text on a normal keyboard. No typos and no corrections: it types what you ask for.
Characters that a US keyboard does not have, such as ü, appear at the right time but without a real key press.

**Scrolling.** Learned from mouse wheels on search result pages. No touchpad, no dragging of the scroll bar, only up and down.
A list inside the page is scrolled when you click something in it. If both ends of a drag are in such a list, it jumps there at once. A list inside another scrolling box gets
more scrolling than a person would need.

**Dropdowns.** Chrome draws the list of a `<select>` outside the page, where a recording cannot see it. During a `select` step
you see a stand-in with the same options, so it may look a little different from the real one.

**Sampling.** Movements are learned at 60 positions per second. Finer trembling is not in there.

**Only the browser.** `play` works in Chrome, Edge or Chromium. For other programs, record the screen and use `render`.

**Tested on Windows.** The author's computer runs Windows 11. The automatic tests on GitHub run on Linux. Nobody has tried
macOS yet.
