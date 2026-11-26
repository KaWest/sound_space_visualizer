"""Main window: wires audio -> analyzer -> scenes -> post-processing -> screen + UI."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import moderngl
import moderngl_window as mglw
from imgui_bundle import imgui

from .audio import AudioAnalyzer, AudioFeatures, MicSource, SilentSource, WavFileSource, list_input_devices
from .audio.analyzer import FFT_SIZE
from .render.gfx import Gfx
from .render.post import PostProcessor, RenderSettings
from .scenes import DEBUG_SCENES, SCENE_CLASSES
from .scenes.manager import SceneManager
from .ui.imgui_renderer import ImguiRenderer
from .ui.panel import ControlPanel

SCREENSHOT_DIR = Path("screenshots")


class App(mglw.WindowConfig):
    gl_version = (4, 1)
    title = "Sound Space Visualizer"
    window_size = (1600, 900)
    aspect_ratio = None
    resizable = True
    vsync = True

    @classmethod
    def add_arguments(cls, parser):
        parser.add_argument("--wav", type=str, default=None, help="Play and visualize a WAV file instead of the mic")
        parser.add_argument("--no-play", action="store_true", help="With --wav: analyze without playing sound")
        parser.add_argument("--device", type=int, default=None, help="Input device index (see --list-devices)")
        parser.add_argument("--scene", type=int, default=1, help="Start scene, 1-5 (0 = audio test)")
        parser.add_argument("--capture", type=float, default=None, metavar="SECONDS",
                            help="Save a screenshot after SECONDS and quit; for testing")
        parser.add_argument("--no-ui", action="store_true", help="Start with the control panel hidden")
        parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                            help="Override a parameter of the start scene, e.g. --set relativistic=1")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        imgui.create_context()
        imgui.get_io().set_ini_filename("")  # don't litter imgui.ini
        self.imgui = ImguiRenderer(self.wnd)

        self.settings = RenderSettings()
        self.gfx = Gfx(self.ctx)
        self.post = PostProcessor(self.gfx, self._render_size())
        scene_classes = SCENE_CLASSES + DEBUG_SCENES
        self.n_main_scenes = len(SCENE_CLASSES)
        self.manager = SceneManager([cls(self.gfx) for cls in scene_classes], self.post, self.settings)
        start = self.argv.scene
        self.manager.active = len(scene_classes) - 1 if start == 0 else min(max(start, 1), 5) - 1

        self.panel = ControlPanel()
        self.panel.visible = not self.argv.no_ui
        self._apply_overrides(self.manager.current, self.argv.set)
        self.audio = AudioFeatures()
        self.input_devices: list[tuple[int, str]] = []
        self.device_index: int | None = self.argv.device
        self._screenshot_requested = False
        self._open_source()

    @staticmethod
    def _apply_overrides(scene, overrides: list[str]) -> None:
        for item in overrides:
            key, _, raw = item.partition("=")
            if key not in scene.values:
                raise SystemExit(f"Unknown parameter {key!r} for scene {scene.name!r}. "
                                 f"Options: {', '.join(scene.values)}")
            current = scene.values[key]
            if isinstance(current, bool):
                value = raw.lower() in ("1", "true", "yes", "on")
            elif isinstance(current, tuple):
                value = tuple(float(x) for x in raw.split(","))
            else:
                value = type(current)(float(raw))
            scene.set_value(key, value)

    # --- audio ---------------------------------------------------------
    def _open_source(self) -> None:
        if self.argv.wav:
            self.source = WavFileSource(self.argv.wav, play=not self.argv.no_play)
        else:
            try:
                self.input_devices = list_input_devices()
            except Exception as e:
                self.input_devices = []
                print(f"Could not list audio devices: {e}", file=sys.stderr)
            self.source = MicSource(self.device_index)
        try:
            self.source.start()
            if isinstance(self.source, MicSource):
                self.device_index = self.source.device
        except Exception as e:
            msg = f"Audio unavailable: {e}"
            print(msg, file=sys.stderr)
            self.source = SilentSource(msg)
        self.analyzer = AudioAnalyzer(self.source.sample_rate)

    def select_device(self, index: int) -> None:
        self.source.stop()
        self.device_index = index
        self._open_source()

    # --- sizing --------------------------------------------------------
    def _render_size(self) -> tuple[int, int]:
        # Scale relative to the logical window size, not the Retina buffer size.
        w, h = self.wnd.size
        return int(w * self.settings.render_scale), int(h * self.settings.render_scale)

    def resize_targets(self) -> None:
        self.post.resize(self._render_size())

    def on_resize(self, width: int, height: int) -> None:
        self.imgui.resize(width, height)
        self.resize_targets()

    # --- frame ---------------------------------------------------------
    def on_render(self, time_s: float, frametime: float) -> None:
        self.audio = self.analyzer.process(self.source.read_latest(FFT_SIZE), frametime)
        self.gfx.update_audio(self.audio)
        self.panel.record(self.audio)

        self.manager.update(frametime, self.audio)
        mix = self.manager.render()
        bw, bh = self.wnd.buffer_size
        self.post.apply(self.ctx.screen, (0, 0, bw, bh), mix, time_s, self.settings)

        if self._screenshot_requested:
            self._screenshot_requested = False
            self._save_screenshot()

        imgui.get_io().delta_time = max(frametime, 1e-4)
        imgui.new_frame()
        self.panel.draw(self)
        imgui.render()
        self.imgui.render(imgui.get_draw_data())

        if self.argv.capture is not None and time_s >= self.argv.capture:
            self._save_screenshot()
            self.wnd.close()

    def _save_screenshot(self) -> None:
        from PIL import Image

        bw, bh = self.wnd.buffer_size
        data = self.ctx.screen.read(viewport=(0, 0, bw, bh), components=3)
        img = Image.frombytes("RGB", (bw, bh), data).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        SCREENSHOT_DIR.mkdir(exist_ok=True)
        path = SCREENSHOT_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-{self.manager.current.name.replace(' ', '_')}.png"
        img.save(path)
        print(f"Saved {path}")

    # --- input ---------------------------------------------------------
    def on_key_event(self, key, action, modifiers):
        self.imgui.key_event(key, action, modifiers)
        if imgui.get_io().want_capture_keyboard or action != self.wnd.keys.ACTION_PRESS:
            return
        keys = self.wnd.keys
        number_keys = [keys.NUMBER_0, keys.NUMBER_1, keys.NUMBER_2, keys.NUMBER_3, keys.NUMBER_4, keys.NUMBER_5]
        if key in number_keys:
            n = number_keys.index(key)
            self.manager.switch(len(self.manager.scenes) - 1 if n == 0 else n - 1)
        elif key == keys.H:
            self.panel.visible = not self.panel.visible
        elif key == keys.F:
            self.wnd.fullscreen = not self.wnd.fullscreen
        elif key == keys.S:
            self._screenshot_requested = True
        else:
            self.manager.current.on_key(key, keys)

    def on_mouse_position_event(self, x, y, dx, dy):
        self.imgui.mouse_position_event(x, y, dx, dy)

    def on_mouse_drag_event(self, x, y, dx, dy):
        self.imgui.mouse_drag_event(x, y, dx, dy)

    def on_mouse_scroll_event(self, x_offset, y_offset):
        self.imgui.mouse_scroll_event(x_offset, y_offset)

    def on_mouse_press_event(self, x, y, button):
        self.imgui.mouse_press_event(x, y, button)

    def on_mouse_release_event(self, x, y, button):
        self.imgui.mouse_release_event(x, y, button)

    def on_unicode_char_entered(self, char):
        self.imgui.unicode_char_entered(char)

    def on_close(self) -> None:
        self.source.stop()
        self.manager.release()
        self.imgui.shutdown()


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--list-devices" in args:
        for idx, name in list_input_devices():
            print(f"{idx:3d}  {name}")
        return
    if "--window" not in args and "-wnd" not in args:
        args = ["--window", "glfw", *args]
    mglw.run_window_config(App, args=args)
