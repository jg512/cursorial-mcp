# cursorial

[![tests](https://github.com/jg512/cursorial-mcp/actions/workflows/tests.yml/badge.svg)](https://github.com/jg512/cursorial-mcp/actions/workflows/tests.yml)

**A mouse, wheel and keyboard that move like a person's, for demo videos of your own app.**

*Cursorial* is a real word. It describes animals that are built for running. This one is built for running a cursor.

You say what should happen: click this button, drag that photo, type a name. `cursorial` decides how a hand would do it:
which way the cursor goes, when it slows down, how long it waits before the click, how the keys follow each other. You
can use it from Python, from the command line, or let an AI agent such as Claude Code or Codex use it through MCP.

<p align="center"><img src="docs/assets/demo.gif" width="800" alt="A cursor creates an album, drags a photo into it, sets a slider, types a name, scrolls down, picks a print size and orders"></p>

Nobody touched the mouse. This is [the example app](examples/photo-desk), and these six lines became the picture above:

```json
[
  {"selector": "#new", "wait": 0.4},
  {"selector": "#coast", "drag_to": {"selector": "#album"}, "wait": 0.3},
  {"selector": "#light", "drag_to": {"value": 72}, "wait": 0.2},
  {"selector": "#name", "type": "Summer by the sea", "wait": 0.2},
  {"selector": "#size", "select": "Poster", "wait": 0.4},
  {"selector": "#send", "wait": 0.3}
]
```

The first four of them again, once with the cursor most scripts have and once with this one:

<p align="center"><img src="docs/assets/versus.gif" width="900" alt="Left: a scripted cursor in straight lines at steady speed. Right: cursorial"></p>

The timing and the movement are learned from recordings of real people. There is no GPU in it, and using it needs no
PyTorch: the model is a 4 MB file that comes with the package and runs on numpy.

## Start here

| If you want to… | Read |
|---|---|
| connect it to Claude Code, Codex, Cursor, VS Code or Gemini CLI | [For agents](docs/agents.md) |
| use it from Python or the command line | [Using it](docs/using-it.md) |
| understand the idea with no background in machine learning | [Beginner's guide](docs/beginners-guide.md) |
| know how each part works | [How it works](docs/how-it-works.md) |
| know how close to real people it is, and how we checked | [Results](docs/results.md) |
| know where it falls short | [Limits](docs/limits.md) |
| see what we tried and dropped | [What didn't work](docs/what-didnt-work.md) |
| find the data, or train it yourself | [Datasets and training](docs/datasets.md) |

## Try it in two minutes

You need [uv](https://docs.astral.sh/uv/), Google Chrome or Edge, and [ffmpeg](https://ffmpeg.org/) if you want videos.

```bash
git clone https://github.com/jg512/cursorial-mcp && cd cursorial-mcp
uv sync
python -m http.server 8123 --bind 127.0.0.1 --directory examples/photo-desk
```

In a second terminal, in the same folder:

```bash
uv run cursorial play http://localhost:8123 --steps @examples/photo-desk/demo.json --size 960x540
uv run cursorial play http://localhost:8123 --steps @examples/photo-desk/demo.json --size 960x540 --headless --record demo.mp4
```

The first command shows the run in a browser window. The second one gives you a finished video. Call the file
`demo.gif` and you get a GIF.

## Give it to your agent

Install it once, then tell your agent about it:

```bash
uv tool install git+https://github.com/jg512/cursorial-mcp
claude mcp add --scope user cursorial -- cursorial serve     # Claude Code
codex mcp add cursorial -- cursorial serve                   # Codex
```

Then ask for something like *"Record a short demo of my app on localhost:5173: create a project, rename it, and export
it."* The agent looks up the real buttons with `list_elements`, tries the run with `play_demo`, and records it. Other
clients and all tools are in [For agents](docs/agents.md).

## The pipeline in one picture

<p align="center"><img src="docs/assets/pipeline.svg" width="860" alt="You or an agent give steps; learned models decide when, which way, and the rhythm of keys and wheel; guards check the result; it goes to your app, a video or plain numbers"></p>

1. **Steps** are a list of things to do. Each one is checked first, so a typo is an error and not a strange video.
2. **When**: a small network draws how long the move takes, the pause before the click and how long the button is held.
   It draws them together, because in real life they belong together.
3. **Which way**: a second network draws the whole path at once, with its curve, its speed and its small corrections.
4. **Keys and wheel** get their own rhythm: fast letter pairs, slower spaces, wheel notches in short flicks.
5. **Guards** make sure it is usable. The cursor ends inside the target, does not wander off, and never presses on
   something that slid in between.

## How close is it?

The same seven moves, drawn at random from the recordings. Each dot is one screen frame, so wide gaps mean fast.

<p align="center"><img src="docs/assets/compare.gif" width="900" alt="The same moves by a real person, by cursorial and as a straight line"></p>

We compare against people the model has never seen. The number is the distance between two distributions: 0 means the
same, and two groups of real people do not reach 0 either.

| What we measured | cursorial | Two groups of real people | Always the same value |
|---|---|---|---|
| Time from key to key | **0.061** | 0.054 | 0.308 |
| How long a key is held | **0.044** | 0.075 | 0.307 |
| Time between wheel notches | **0.067** | 0.080 | 0.304 |
| Pause between two flicks of the wheel | **0.030** | 0.046 | 0.305 |
| Time a click movement takes | **0.021** | 0.037 | |
| Time a drag takes | **0.034** | 0.112 | |
| How long a click is held | **0.099** | 0.104 | |

**Not proven yet:** two drag timings, the short waits right after pressing and right before letting go, **failed** our test
on new people. We think the recordings are to blame, but we cannot show it. The people in the data are few (11 for
clicks), nobody has run a blind test with viewers, and a trained detector still tells our click movements from real ones
better than chance. All of it is in [Results](docs/results.md) and [Limits](docs/limits.md).

## What it is for

Demos, tutorials, screen recordings, and tests of your own app. That is why `play` only opens `localhost`, and why we
do not work on getting past bot checks. Please do not use it for that. If a website wants to know whether you are a
person, it should get an honest answer.

## What is in the box

```
src/cursorial/       what you use
  play.py            runs the steps in Chrome, records the video
  render.py          draws a cursor onto a video you already have
  core.py            clicks, drags and double clicks (numpy only)
  rhythm.py          typing and scrolling (numpy only)
  server.py, cli.py  MCP server and command line
  weights/           the trained model, 4 MB
  lab/               downloading data, training and checking; only needed to train it yourself
examples/            a small app and a demo for it
skills/              a skill file for agents
docs/                the guides above, with the raw test output in docs/results/
tests/               44 tests, many in a real browser
```

## Licence and data

The code is [MIT](LICENSE). The model was trained on three public datasets, all CC BY 4.0. If you pass the model on, name
their authors; [NOTICE](NOTICE) has the text. The recordings themselves are not in this repository, but one command
[downloads them](docs/datasets.md).
