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
