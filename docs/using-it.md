# Using it

[← Back to the README](../README.md) · Previous: [For agents](agents.md) · Next: [Beginner's guide](beginners-guide.md)

## Install

```bash
uv tool install git+https://github.com/jg512/cursorial-mcp      # the command
uv add git+https://github.com/jg512/cursorial-mcp               # or as a library in your project
```

Python 3.12 or newer. `play` needs Chrome or Edge (or run `cursorial install-browser`). Videos need `ffmpeg`.

## Record a demo of your app

Start your app, look up what is on the page, write the steps, record:

```bash
cursorial elements http://localhost:5173
cursorial play http://localhost:5173 --steps @steps.json                                # watch it first
cursorial play http://localhost:5173 --steps @steps.json --headless --record demo.mp4
```

```json
[
  {"selector": "#new", "wait": 0.6},
  {"selector": "#title", "type": "Summer by the sea", "wait": 0.4},
  {"selector": "#save", "wait": 0.7}
]
```

All kinds of steps are listed in [For agents](agents.md#steps). Videos have the size of the page, 1280 × 720 unless you
say `--size 960x540`, at 60 frames per second. If the file name ends in `.gif`, you get a GIF, at most 800
pixels wide; for another width, record an `.mp4` and convert it with ffmpeg. While recording, the cursor is drawn into the video and not shown in the window.

`--style calm`, `normal` or `fast` changes the pace. `--seed 7` gives the same movement every time; try a few seeds if you
do not like one.

On Windows PowerShell, keep steps in a file and quote the argument: `--steps "@steps.json"`.

## Put a cursor on a video you already have

Say when and where each click happens. The cursor starts early enough to arrive on time.

```bash
cursorial render screen.mp4 out.mp4 --clicks '[{"t": 1.5, "x": 300, "y": 200, "size": 60}, {"t": 3.2, "x": 800, "y": 420}]'
```

`t` is the second of the click, `x` and `y` are pixels in the video, and `size` is the smaller side of the button. Add
`"double": true` for a double click, or `"to": [900, 300]` and `"to_t": 4.8` for a drag. If two clicks are so close that
nobody could make them, you get an error. If they are only a bit too close, `rushed_clicks_at_s` in the answer names them.

## From Python

```python
from cursorial.core import Mouse
from cursorial.play import play

mouse = Mouse(style="calm", seed=3)
move = mouse.move((100, 600), (840, 220), size=48)
move.t, move.xy              # when the cursor is where, in ms and pixels
move.press, move.release     # when the button goes down and up

mouse.drag((0, 0), (200, 300), (700, 320))
mouse.double((0, 0), (200, 300))
mouse.hands.type("hello")    # [(key down, key up), ...] in ms
mouse.hands.scroll(8)        # the time of each wheel notch in ms

play("http://localhost:5173", [{"selector": "#new"}], record="demo.mp4", headless=True)
```

A `Mouse` keeps its personality. Someone who holds buttons a little longer does so in every move.
