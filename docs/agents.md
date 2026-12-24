# For agents

[← Back to the README](../README.md) · Next: [Using it](using-it.md)

`cursorial` is an MCP server. MCP is the common plug that lets AI agents use outside tools, so it works with any client
that can start a local server.

## Set it up

Install it once. You need [uv](https://docs.astral.sh/uv/), Chrome or Edge, and ffmpeg for videos.

```bash
uv tool install git+https://github.com/jg512/cursorial-mcp
```

No Chrome or Edge? Run `cursorial install-browser` once. To update later: `uv tool upgrade cursorial`.

**Claude Code**

```bash
claude mcp add --scope user cursorial -- cursorial serve
```

**Codex**

```bash
codex mcp add cursorial -- cursorial serve
```

or in `~/.codex/config.toml`:

```toml
[mcp_servers.cursorial]
command = "cursorial"
args = ["serve"]
tool_timeout_sec = 300
```

**Cursor** (`~/.cursor/mcp.json`), **Gemini CLI** (`~/.gemini/settings.json`), **VS Code** and **Copilot CLI** (`.mcp.json` in the
project), **Claude Desktop** and most others:

```json
{ "mcpServers": { "cursorial": { "command": "cursorial", "args": ["serve"] } } }
```

Older VS Code versions read `.vscode/mcp.json` instead, where the outer key is `servers`.

**Without installing**, use `uvx` as the command. The first start downloads everything and can be too slow for a client
with a short start limit:

```json
{ "command": "uvx", "args": ["--from", "git+https://github.com/jg512/cursorial-mcp", "cursorial", "serve"] }
```

If the client cannot find `cursorial`, give it the full path. `uv tool dir --bin` prints the folder.

There is also a skill file, [`skills/cursorial/SKILL.md`](../skills/cursorial/SKILL.md). Copy the folder to
`~/.claude/skills/` (Claude Code) or `~/.agents/skills/` (Codex) and the agent knows how to plan a good demo.

## The tools

| Tool | What it does |
|---|---|
| `list_elements` | Lists what can be clicked, typed into or dragged on a page, with a CSS selector for each. Call it first instead of guessing |
| `play_demo` | Carries out the steps in Chrome. With `record` it saves an MP4 with the cursor in it |
| `render_cursor` | Draws a moving, clicking cursor onto a video that already exists |
| `generate_motion` | Returns one move as plain numbers, for your own renderer |

A good order is: `list_elements`, then `play_demo` with `headless: true` until no error comes back, then the same steps
with `record`.

## Steps

| Step | Does |
|---|---|
| `{"selector": "#save"}` | click; scrolls there first if it is further down |
| `{"x": 300, "y": 200, "size": 40}` | click a point |
| `{"selector": "#photo", "double": true}` | double click |
| `{"selector": "#menu", "hover": true}` | only move there |
| `{"selector": "#card", "drag_to": {"selector": "#album"}}` | drag and drop |
| `{"selector": "#volume", "drag_to": {"value": 70}}` | set a slider |
| `{"selector": "#name", "type": "Summer"}` | click, then type |
| `{"scroll": 600}`, `{"scroll_to": "#prices"}` | turn the wheel; a negative number goes up |
| `{"wait_for": "#done"}` | wait until something appears |

Every step can have `"wait": 0.8`, the seconds before it starts. A short wait gives viewers time to read.

## What an agent can rely on

* **An error means it did not happen, and says why**: the element is covered, it is not on the page, the slider does not
  reach that value, the page cannot scroll further.
* **It does not press on the wrong thing.** Right before each press it checks what is really under the cursor. If the page
  moved, it aims again.
* **It never overwrites a file.** Pick a new name for each video.
* **It only opens localhost.** Other addresses are refused, also when a local page links or redirects to them.
* **The steps are real.** `list_elements` with steps, and `play_demo` without a video, still press the buttons in the app.
* **Same `seed`, same movement.** Useful when only one step should change.
