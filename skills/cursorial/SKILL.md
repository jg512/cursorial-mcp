---
name: cursorial
description: Record a demo or tutorial video of the user's own web app on localhost, with a cursor, wheel and typing that move like a person's, or draw a cursor onto an existing screen recording. Use when the user asks for a demo video, product walkthrough, tutorial clip or GIF of their app.
---

# Recording a demo with cursorial

Use the MCP tools (`list_elements`, `play_demo`, `render_cursor`). Without them, the command line does the same:
`cursorial elements URL`, `cursorial play URL --steps @steps.json --headless --record out.mp4`, `cursorial render`.

1. Make sure the app runs on localhost. Prefer test data: every step really happens in the app, also in trial runs.
2. Agree on a story of 4 to 8 steps with one result at the end. Shorter is better.
3. Call `list_elements` and use its selectors. Do not guess. For menus and dialogs, pass the steps that open them.
4. Run `play_demo` with `headless: true` and no `record`. If it raises an error, fix that step. Do not work around it with
   coordinates if a selector exists.
5. Put the app back to its starting state. Record the same steps with `record` and a new file name.
6. Look at a few frames of the video before you say that it is done, for example
   `ffmpeg -i demo.mp4 -vf "fps=1,scale=480:-1,tile=4x5" -frames:v 1 sheet.png`.

During a wait the cursor rests, as a real hand does. To point at something while you explain it, use a `hover` step on it and then a wait.

Good pacing: `"wait": 0.5` to `1.0` before a step that needs reading, `wait_for` after anything that loads, `style: "calm"` for
tutorials. If one movement looks odd, change `seed`.

For a GIF, let `record` end in `.gif`. For a small video or GIF use `size: "960x540"`, so that text stays readable.

Dropdowns: `{"selector": "#size", "select": "Poster"}`. Rename: `{"selector": "#name", "clear": true, "type": "New name"}`. Close a dialog: `{"keys": "Escape"}`.

Limits: only localhost, only up and down scrolling, no overwriting of files. It is a presentation tool. Do not use it to get past
bot checks, and do not feed its numbers into tools that act on other people's websites.
