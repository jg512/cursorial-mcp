# Photo desk

A made-up app in one HTML file, for trying cursorial without having an app of your own.

```bash
python -m http.server 8123 --bind 127.0.0.1 --directory examples/photo-desk
```

In a second terminal:

```bash
cursorial play http://localhost:8123 --steps @examples/photo-desk/demo.json --size 960x540                              # watch it
cursorial play http://localhost:8123 --steps @examples/photo-desk/demo.json --size 960x540 --headless --record demo.mp4  # get a video
```

`demo.json` presses a button, drags a photo into the album, sets a slider, types a name, scrolls down to a part
that is not visible at first, picks a print size and orders.
