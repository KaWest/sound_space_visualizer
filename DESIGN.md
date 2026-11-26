# Sound Space Visualizer: Design Plan

A real-time, microphone-driven visualizer with five selectable space scenes, rendered on the GPU.

## 1. Goals and constraints

| Goal | Target |
|---|---|
| Audio-to-pixel latency | < 50 ms (perceptually "in sync") |
| Frame rate | 60 fps at 1080p (dev machine: Intel i9 + Radeon Pro 5500M, OpenGL 4.1), with a resolution-scale fallback |
| Scenes | 5, hot-switchable with a crossfade |
| Controls | On-screen UI panel plus keyboard shortcuts, hideable for a clean fullscreen view |
| Platform | macOS first (this machine), portable to Linux and Windows |

**macOS constraint that shapes the design:** OpenGL on macOS stops at **4.1 core**. There are no compute shaders and no SSBOs. All simulation therefore runs either in fragment shaders (procedural, stateless), in vertex shaders driven by time plus per-instance seeds, or on the CPU with numpy, uploaded as instance buffers. No scene below needs compute shaders.

## 2. Tech stack

The repo is already a `uv` Python 3.11 project, so the stack stays in Python and pushes the heavy work to GLSL.

| Concern | Library | Why |
|---|---|---|
| Microphone capture | `sounddevice` (PortAudio) | Low-latency callback stream, cross-platform |
| DSP | `numpy` (`numpy.fft.rfft`) | Fast enough for 2048-point FFTs at 60 Hz |
| Window, GL context, input | `moderngl-window` (glfw backend) | Thin wrapper, handles resize, fullscreen and the timer |
| Rendering | `moderngl` | Clean Pythonic OpenGL 3.3/4.1, framebuffers, instancing |
| UI overlay | `imgui-bundle` | Immediate-mode sliders, toggles and colour pickers on top of the GL frame |
| Math | `pyglm` | Camera matrices |

## 3. Architecture

```
┌──────────────┐  PortAudio callback   ┌──────────────┐  per frame   ┌──────────────────┐
│ Mic (48 kHz) │ ────────────────────▶ │ Ring buffer  │ ───────────▶ │ AudioAnalyzer    │
└──────────────┘   512-sample blocks   │ (4096, lock) │  latest 2048 │ FFT → features   │
                                       └──────────────┘              └────────┬─────────┘
                                                                              │ AudioFeatures (frozen dataclass)
                                                                              ▼
┌────────────┐  params  ┌────────────────────────────────────────────────────────────────┐
│ UI (imgui) │ ───────▶ │ SceneManager: active scene, crossfade, shared post-processing │
│ + hotkeys  │          └───────┬────────────────────────────────────────────────────────┘
└────────────┘                  │ update(dt, features, params) / render(target_fbo)
                                ▼
      Hyperspace · Aurora · Interplanetary · Interstellar · BlackHole
                                │ HDR float framebuffer
                                ▼
                 Bloom → (motion blur) → ACES tone map → screen → UI
```

### Proposed module layout

```
sound_space_visualizer/
  app.py                 # moderngl-window App: main loop, hotkeys, wiring
  audio/
    capture.py           # sounddevice InputStream → ring buffer; device selection
    analyzer.py          # FFT, bands, envelopes, onset/beat, auto-gain
    sources.py           # MicSource, WavFileSource (for testing and demos)
  render/
    post.py              # HDR target, bloom chain, tone mapping, crossfade
    camera.py
    starfield.py         # shared star catalogue generator (used by 4 scenes)
    shaders/             # *.glsl, with a tiny #include preprocessor (noise.glsl, common.glsl)
  scenes/
    base.py              # Scene ABC + Param definitions
    hyperspace.py  aurora.py  interplanetary.py  interstellar.py  blackhole.py
  ui/
    panel.py             # Builds widgets automatically from each scene's Param list
  config.py              # Persisted settings (last scene, device, per-scene params) as JSON
tests/
```

## 4. Audio pipeline

### 4.1 Capture
- `sounddevice.InputStream(samplerate=48000, blocksize=512, channels=1, latency='low')`, about 10.7 ms per block.
- The callback only copies into a ring buffer under a short lock. No DSP runs in the callback.
- Device picker in the UI, with a fallback to the system default. Show a clear message if macOS microphone permission is denied (the terminal app needs mic access in System Settings → Privacy).

### 4.2 Analysis (once per rendered frame)
1. Take the latest **2048 samples** and apply a Hann window, then `rfft`. That gives 23.4 Hz bins and about 43 ms of history.
2. Fold the bins into **32 log-spaced bands** (30 Hz to 16 kHz), converted to dB.
3. Derive these features:

| Feature | Definition | Typical use |
|---|---|---|
| `level` | RMS of the time-domain frame | Overall intensity, speed |
| `bass`, `mid`, `treble` | Band energy for 30–250 Hz, 250 Hz–4 kHz, 4–16 kHz | Main modulation sources |
| `spectrum[32]` | Normalized band magnitudes | Uploaded as a 1D texture for shaders |
| `flux` | Positive spectral flux (frame-to-frame increase) | Transient energy |
| `onset` | Flux above an adaptive threshold (median + k·MAD over about 1 s) → impulse that decays to 0 | Flashes, pulses, spawns |
| `beat_phase` | Optional: tempo estimate from onset autocorrelation, phase 0 to 1 | Rhythmic pulsation (black hole) |
| `centroid` | Spectral centroid, normalized | Colour and hue shifts |

4. **Envelope smoothing:** each scalar gets an asymmetric one-pole filter (fast attack of about 10 ms, slow release of 150–400 ms), so visuals snap on hits and decay gracefully.
5. **Auto-gain:** divide each feature by a slowly decaying running peak (or 95th percentile over about 10 s), so a quiet room and a loud concert both use the full 0 to 1 range. A noise gate stops visuals from crawling on room hiss. The UI exposes `sensitivity` and `gate` sliders.

The output is an immutable `AudioFeatures` dataclass handed to the scene. The scene never touches raw audio.

### 4.3 Modulation mapping
Each scene declares *named modulation targets* (for example `tunnel_turbulence`) with a default source (`bass`), amount and curve. Defaults are hard-coded and tuned per scene. An "Advanced" UI section can later expose a small mod matrix so users can remap sources. This keeps scene code clean: `self.mod("tunnel_turbulence")` returns the mapped, scaled value.

## 5. Rendering framework

### 5.1 Scene interface
```python
class Scene(ABC):
    name: str
    params: list[Param]          # FloatParam, BoolParam, ColorParam, EnumParam, ...
    def init(self, ctx: moderngl.Context) -> None: ...
    def update(self, dt: float, audio: AudioFeatures) -> None: ...
    def render(self, target: moderngl.Framebuffer) -> None: ...
    def on_key(self, key) -> bool: ...   # scene-specific hotkeys (e.g. Space = jump)
    def release(self) -> None: ...
```
`Param` objects carry name, range, default and tooltip. The UI panel builds itself from them, so adding a slider means adding one line in the scene.

### 5.2 Shared post-processing
- All scenes render to an **RGBA16F HDR** framebuffer at `render_scale × window size` (default 1.0, drop to 0.5–0.75 for the black hole on weaker GPUs).
- **Bloom:** threshold, then a 5–6 level dual-filter (Kawase) down/up chain. This is essential for star glow, streaks and the accretion disk.
- **Tone map:** ACES fit, plus exposure, plus subtle film grain and vignette.
- **Crossfade:** when switching scenes, both scenes render into separate HDR targets for about 1.5 s and blend. Hyperspace exit and entry can use a white flash instead.

### 5.3 Shared building blocks
- `noise.glsl`: value/simplex noise, fbm, domain warping, curl noise.
- `starfield`: a numpy-generated catalogue (direction, magnitude from a power law, colour temperature mapped to RGB with a blackbody approximation). Rendered as instanced point sprites, or baked into a **cubemap** for the black hole's lensed background.

## 6. Scenes

### 6.1 Hyperspace jump
**Look:** classic stars stretching into streaks, a flash, then a swirling blue-white tunnel. On exit, the streaks collapse back into points.

**State machine** (driven by the **Hyperspace toggle**: UI switch and `Space` key):
```
CRUISE ──toggle on──▶ CHARGE (≈1.2 s) ──▶ JUMP flash (≈0.3 s) ──▶ TUNNEL ──toggle off──▶ EXIT (≈0.8 s) ──▶ CRUISE
```
- A single `warp` value from 0 to 1 is eased through the states and drives everything. That makes the toggle safe to flip at any time, including reversing mid-charge.

**Implementation:**
- **Stars:** about 4000 instanced line quads in 3D. Each star's streak length is `velocity × shutter`. In CHARGE the velocity rises exponentially, so points become lines radiating from the vanishing point. A slight blue shift at high warp.
- **Tunnel:** fullscreen fragment shader using cylindrical coordinates (angle, depth = 1/r). Animated fbm noise is scrolled along depth to produce streaky blue/white bands. Faded in by `warp`.
- **Flash:** additive white plus radial blur at the JUMP moment.

**Audio mapping:**

| Target | Source |
|---|---|
| Cruise drift speed | `level` |
| Tunnel turbulence and twist | `bass` |
| Tunnel band brightness flicker | `onset` |
| Streak colour tint (blue to violet) | `centroid` |

**Params:** jump toggle, star density, cruise speed, tunnel colour, flash on/off, audio reactivity.

### 6.2 Aurora borealis
**Look:** dark night sky gradient, twinkling stars, a dark mountain or treeline silhouette, and folding aurora curtains, optionally mirrored in a calm lake.

**Implementation** (fullscreen fragment shader):
- **Curtains:** volumetric raymarch through a thin altitude shell (about 100–300 km scaled). Curtain positions come from 2–3 domain-warped 1D noise "ribbons" in the horizontal plane. Density inside the shell is `ribbon_mask × vertical_falloff × ray_striations`. About 32–48 steps, accumulated additively (aurora is emissive).
- **Colour by altitude** using a user-editable 3-stop gradient: low (classic oxygen green, 557.7 nm), mid, and high (red/violet). The density-weighted sample altitude picks the colour, so curtains get physically plausible green bases with red tops.
- **Vertical rays:** high-frequency noise along the curtain, scrolled horizontally for the characteristic shimmering.
- **Foreground:** procedural silhouette via 1D fbm heightline. Optional lake reflection: mirror the sky ray, add ripple distortion, darken.

**Params (as requested):**
- **Intensity** (0 to 2): scales emission and curtain coverage. It also blends from "faint arc" to "full storm" by widening the noise threshold.
- **Colours:** three colour pickers (low, mid, high), plus presets: *Classic green*, *Green + purple*, *Red storm*, *Pastel pink/blue*.
- Also: curtain speed, fold amount, height, star brightness, lake on/off.

**Audio mapping:**

| Target | Source |
|---|---|
| Curtain brightness | `bass` (smoothed, slow release so it "breathes") |
| Fold and ripple speed | `mid` |
| Ray shimmer amount | `treble` |
| Surge pulse travelling along the curtain | `onset` (spawns a brightness wave with a position and travel speed) |
| Slight hue drift within the palette | `centroid` |

### 6.3 Interplanetary travel
**Look:** high-speed flight through a planetary system. Planets of different types slide past with strong parallax, asteroid debris whips by, dust streaks, and a distant sun lights everything from one side.

**Implementation:**
- **World recycling:** the camera stays at the origin moving along -Z. Objects live in a pool. When one passes behind the camera, it respawns far ahead with new random parameters. This gives infinite travel with a fixed budget.
- **Planets** (3–6 in the pool): rendered as **ray-traced sphere impostors** (a billboard quad, with exact ray-sphere intersection in the fragment shader). That gives perfect silhouettes cheaply. Procedural surface types:
  - Rocky/cratered (fbm plus crater function), gas giant (latitude bands plus domain-warped storms), ice (bright, fractured noise), lava (emissive cracks).
  - Atmosphere rim glow (Fresnel), optional rings (ray-plane intersection with radial noise bands, shadowed by the planet).
  - Lambert plus terminator softening from a single directional sun.
- **Debris:** 300–800 instanced low-poly asteroids (noise-displaced icospheres, 3–4 mesh variants). Per-instance seed gives rotation axis and speed, computed in the vertex shader. Positions are updated on the CPU with numpy (cheap at this count).
- **Dust:** a few thousand instanced streak lines, like hyperspace stars but shorter, for a sense of speed.
- **Backdrop:** starfield plus faint nebula fbm.

**Audio mapping:**

| Target | Source |
|---|---|
| Travel speed | `level` (with a floor, so the scene never stops) |
| Camera shake and FOV punch | `bass` + `onset` |
| Debris burst (temporary density spike) | strong `onset` |
| Dust sparkle and brightness | `treble` |
| Nebula hue | `centroid` |

**Params:** base speed, planet frequency, debris density, camera shake, sun angle, nebula on/off.

### 6.4 Interstellar travel
**Look:** deliberately minimal. Deep black with sparse, realistically coloured stars that drift slowly. Calm and vast, the contrast scene of the set.

**Implementation:**
- Star catalogue: about 3000–8000 point sprites with a power-law magnitude distribution (few bright, many faint) and blackbody colours (red to white to blue). A few bright stars get subtle diffraction spikes.
- Very slow forward motion with true 3D parallax. Near stars drift visibly, far ones barely move.
- Optional very faint galactic band (low-contrast noise along a great circle).
- **Optional "relativistic" toggle:** at high speed, apply aberration (stars crowd towards the direction of travel) and Doppler colour shift (blue ahead, red behind). Physically grounded and visually striking, while staying minimal.

**Audio mapping (subtle by design):**

| Target | Source |
|---|---|
| Scintillation (twinkle) amount | `treble` |
| Drift speed | slowly smoothed `level` |
| A random star briefly brightens | `onset` |
| Global exposure "breath" | `bass`, small amount |

**Params:** star density, speed, twinkle, galactic band, relativistic effects (toggle plus β slider).

### 6.5 Black hole approach
**Look:** an *Interstellar*-style black hole. A thin, bright accretion disk is lensed into the characteristic shape: the far side of the disk arches over and under the shadow. There is a photon ring, a lensed starfield around the edge, and the camera slowly closes in.

**Implementation** (fullscreen raymarch, the heaviest scene):
- **Geodesic integration:** for each pixel, march a photon in Schwarzschild space using the standard accelerated form `a = -1.5 · h² · r̂ / r⁵` (h = |r × v|). This is cheap per step and gives correct lensing, Einstein ring and photon sphere. About 150–300 steps, with adaptive step size (larger far from the hole).
- **Termination:** `r < r_s` gives black (horizon). Crossing the disk plane between r_in = 3 r_s (ISCO) and r_out samples the disk. Escaping samples the **starfield cubemap** along the final direction.
- **Disk shading:** temperature profile ∝ r^(-3/4) mapped to blackbody colour, plus fbm turbulence in polar coordinates rotating with Keplerian speed (inner rings faster). Optional Doppler beaming (approaching side brighter and bluer) and gravitational redshift. An "artistic" preset turns these down, as the film did, for a symmetric look.
- **Approach:** camera distance follows a slow exponential ease (for example from 40 r_s to 6 r_s over a user-set 2–10 minutes), with a slight orbital drift and small inclination above the disk. At the end it holds or loops back with a fade.
- **Performance:** render at 0.5–0.75 scale and let bloom hide the upscale. Step count is a quality param.

**Audio-driven pulsation (as requested):**

| Target | Source |
|---|---|
| Disk emission and temperature pulse (main "heartbeat") | `bass` envelope, or `beat_phase` when a stable tempo is detected |
| Photon ring brightness | `bass` |
| Spiral density waves rippling outward through the disk | `onset` spawns a wave front that travels from ISCO outward |
| Shadow "breathing" (artistic ±2–3 % scale of r_s) | `bass`, small amount, toggleable for purists |
| Disk turbulence speed | `mid` |
| Lensed-star twinkle | `treble` |

**Params:** approach speed, start/end distance, disk inclination, Doppler on/off, disk colour preset (*film warm*, *physical*), pulsation amount, quality (steps, render scale).

## 7. UI and controls

- **Panel** (imgui, top-left, semi-transparent): scene selector, the active scene's params, an audio section (device, sensitivity, gate, live 32-band spectrum plus level meter), and render settings (render scale, bloom, exposure, fps readout).
- **Hotkeys:** `1`–`5` switch scene, `Space` toggles hyperspace (in scene 1), `H` hides or shows the UI, `F` fullscreen, `S` saves a screenshot, `Esc` quits.
- **Persistence:** last scene, audio device and all params saved to a JSON config on exit.

## 8. Testing and tooling

- **`WavFileSource`:** feeds a WAV file through the exact same analyzer path. This gives deterministic demos and lets you tune without making noise.
- **Unit tests for the analyzer** with synthetic signals: a 60 Hz sine shows up in `bass` only; a click train produces one `onset` per click; silence below the gate produces about 0; auto-gain converges.
- **Headless render smoke test:** a standalone moderngl context renders one frame of each scene into a framebuffer and checks it is not all black (catches shader compile errors in CI).
- **Debug overlay:** a toggle that plots feature traces (level, bass, onset) over the last 5 s, essential for tuning the mappings.

## 9. Milestones

1. **Skeleton:** window, HDR plus tone map, scene manager with crossfade, imgui panel, hotkeys.
2. **Audio:** capture, analyzer, auto-gain, spectrum meter, WAV source, analyzer tests.
3. **Interstellar:** simplest scene. Builds the shared starfield and bloom.
4. **Hyperspace:** reuses the starfield. Adds the state machine and tunnel shader.
5. **Aurora:** volumetric fragment shader, colour and intensity controls.
6. **Interplanetary:** impostor planets, instanced debris, object pooling.
7. **Black hole:** geodesic raymarcher, starfield cubemap, disk, pulsation mapping.
8. **Polish:** mapping tuning with real music and speech, performance pass, config persistence, README.

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Black-hole raymarch too slow at full resolution | Render scale, adaptive steps, quality presets |
| Visuals jittery or "nervous" | Asymmetric envelopes, onset impulses instead of raw values, tuned release times |
| Mic levels vary wildly between rooms | Auto-gain plus gate plus a sensitivity slider |
| macOS GL 4.1 limits | No compute shaders by design; CPU numpy for instance updates |
| Python GIL contention with the audio callback | The callback only does a memcpy into the ring buffer; DSP happens on the render thread once per frame |
| Mic permission silently denied on macOS | Detect an all-zero stream and show an on-screen hint |
