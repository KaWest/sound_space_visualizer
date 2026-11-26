# Sound Space Visualizer

Real-time, microphone-driven space visuals rendered on the GPU. See [DESIGN.md](DESIGN.md) for the full design.

## Run

```bash
uv run main.py                 # live microphone
uv run main.py --wav song.wav  # play a WAV file and visualize it
uv run main.py --list-devices  # list input devices, then pass --device N
uv run main.py --scene 4 --set relativistic=1 --set beta=0.8   # start scene with parameter overrides
uv run main.py --no-ui --capture 6   # screenshot after 6 s and quit (for testing)
```

On macOS the app that launches it (Terminal, iTerm, …) needs microphone access in
System Settings → Privacy & Security → Microphone.

## Controls

| Key | Action |
|---|---|
| `1`–`5` | Hyperspace, Aurora, Interplanetary, Interstellar, Black hole |
| `0` | Audio test scene (shows every audio feature) |
| `H` | Hide/show the control panel |
| `F` | Fullscreen |
| `S` | Save a screenshot to `screenshots/` |
| `Esc` | Quit |

## Tests

```bash
uv run pytest
```

## Web version

A TypeScript + WebGL2 port lives in [`web/`](web/). It runs all five scenes in the browser and
**shares the GLSL shaders** with the Python app: it imports them from
`sound_space_visualizer/render/shaders/` and converts them to GLSL ES 3.00 at load time.

```bash
cd web
npm install
npm run dev        # http://localhost:5173
npm test           # analyzer + scene logic tests (Vitest)
npm run build      # static site in web/dist/
```

It starts with a silent demo beat. Open **Audio** in the panel to use the microphone (the browser
asks for permission; the page must be served over https or from localhost) or to play a music file.
You can also drop an audio file onto the page. Hotkeys match the desktop app.

URL parameters mirror the command-line flags: `?scene=5`, `?set=relativistic=1` (repeatable),
`?noui`, `?audio=silent`.

**Hosting on GitHub Pages:** the workflow in `.github/workflows/pages.yml` tests, builds and
publishes the web app on every push to `main` that touches `web/` or the shaders. One-time setup:
push the repository to GitHub, then go to **Settings → Pages** and set **Source** to **GitHub Actions**.
The site appears at `https://<user>.github.io/<repository>/`. You can also run it by hand from the
**Actions** tab.

**Editing shaders:** they now compile for both desktop OpenGL and WebGL2, so keep them GLSL ES
compatible. Most importantly, there are no implicit int-to-float conversions (write `2.0`, not `2`, in float maths).
Run both test suites after shader changes.
