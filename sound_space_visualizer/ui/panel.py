"""imgui control panel. Widgets for scene params are generated from Param definitions."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

import numpy as np
from imgui_bundle import imgui

from ..audio.analyzer import SOURCES, AudioFeatures
from ..scenes.base import BoolParam, ColorParam, EnumParam, FloatParam, Scene

if TYPE_CHECKING:
    from ..app import App

TRACE_LEN = 300
TRACE_KEYS = ("level", "bass", "mid", "treble", "onset")


class ControlPanel:
    def __init__(self) -> None:
        self.visible = True
        self.traces = {k: deque([0.0] * TRACE_LEN, maxlen=TRACE_LEN) for k in TRACE_KEYS}
        self.show_traces = False

    def record(self, audio: AudioFeatures) -> None:
        for k in TRACE_KEYS:
            self.traces[k].append(audio.get(k))

    def draw(self, app: "App") -> None:
        if not self.visible:
            return
        imgui.set_next_window_pos(imgui.ImVec2(12, 12), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size(imgui.ImVec2(360, 0), imgui.Cond_.first_use_ever)
        imgui.set_next_window_bg_alpha(0.75)
        expanded, _ = imgui.begin("Sound Space Visualizer  (H to hide)")
        if expanded:
            self._scene_section(app)
            self._audio_section(app)
            self._render_section(app)
        imgui.end()

    # ------------------------------------------------------------------
    def _scene_section(self, app: "App") -> None:
        mgr = app.manager
        imgui.separator_text("Scene")
        names = [f"{i + 1}  {s.name}" if i < app.n_main_scenes else f"0  {s.name}"
                 for i, s in enumerate(mgr.scenes)]
        changed, idx = imgui.combo("##scene", mgr.active, names)
        if changed:
            mgr.switch(idx)
        scene = mgr.current
        if scene.status:
            imgui.text_colored(imgui.ImVec4(0.55, 0.8, 1.0, 1.0), scene.status)
        for p in scene.all_params():
            self._param_widget(scene, p)
        if scene.mod_map and imgui.tree_node("Audio mapping"):
            for key, m in scene.mod_map.items():
                imgui.push_id(key)
                imgui.text(m.label or key)
                src_idx = SOURCES.index(m.source)
                imgui.set_next_item_width(110)
                ch, src_idx = imgui.combo("##src", src_idx, list(SOURCES))
                if ch:
                    m.source = SOURCES[src_idx]
                imgui.same_line()
                imgui.set_next_item_width(90)
                _, m.amount = imgui.slider_float("##amt", m.amount, 0.0, 3.0, "x%.2f")
                imgui.same_line()
                imgui.set_next_item_width(80)
                _, m.curve = imgui.slider_float("##crv", m.curve, 0.3, 3.0, "^%.1f")
                imgui.pop_id()
            imgui.tree_pop()

    def _param_widget(self, scene: Scene, p) -> None:
        v = scene.values[p.key]
        if isinstance(p, FloatParam):
            ch, nv = imgui.slider_float(p.label, float(v), p.min, p.max, p.fmt)
        elif isinstance(p, BoolParam):
            ch, nv = imgui.checkbox(p.label, bool(v))
        elif isinstance(p, ColorParam):
            ch, nv = imgui.color_edit3(p.label, list(v))
            nv = tuple(nv)
        elif isinstance(p, EnumParam):
            ch, nv = imgui.combo(p.label, int(v), list(p.options))
        else:
            return
        if p.tooltip:
            imgui.set_item_tooltip(p.tooltip)
        if ch:
            scene.set_value(p.key, nv)

    def _audio_section(self, app: "App") -> None:
        if not imgui.collapsing_header("Audio", imgui.TreeNodeFlags_.default_open):
            return
        a = app.audio
        imgui.text(app.source.name)
        if app.source.error:
            imgui.text_colored(imgui.ImVec4(1, 0.4, 0.3, 1), app.source.error)
        if app.source.suspect_no_permission:
            imgui.text_colored(imgui.ImVec4(1, 0.7, 0.2, 1),
                               "Input is silent. Grant microphone access to this\n"
                               "terminal in System Settings > Privacy & Security.")
        if app.input_devices:
            labels = [name for _, name in app.input_devices]
            ids = [i for i, _ in app.input_devices]
            cur = ids.index(app.device_index) if app.device_index in ids else 0
            ch, cur = imgui.combo("Input", cur, labels)
            if ch:
                app.select_device(ids[cur])

        an = app.analyzer
        _, an.sensitivity = imgui.slider_float("Sensitivity", an.sensitivity, 0.2, 3.0)
        _, an.gate_db = imgui.slider_float("Noise gate", an.gate_db, -90.0, -20.0, "%.0f dBFS")
        imgui.set_item_tooltip("Input below this level is treated as silence")

        width = imgui.get_content_region_avail().x
        imgui.plot_histogram("##spectrum", a.spectrum, scale_min=0.0, scale_max=1.0,
                             graph_size=imgui.ImVec2(width, 60))
        for name in ("level", "bass", "mid", "treble"):
            imgui.progress_bar(min(a.get(name), 1.0), imgui.ImVec2(width - 60, 0), "")
            imgui.same_line()
            imgui.text(name)
        onset_col = imgui.ImVec4(1, 1, 1, 0.3 + 0.7 * a.onset)
        imgui.text_colored(onset_col, "ONSET")
        imgui.same_line()
        imgui.text(f"  {a.level_db:6.1f} dBFS   " + (f"{a.bpm:5.1f} BPM" if a.beat_confidence > 0.3 else ""))
        _, self.show_traces = imgui.checkbox("Feature traces", self.show_traces)
        if self.show_traces:
            for k in TRACE_KEYS:
                imgui.plot_lines(f"##{k}", np.fromiter(self.traces[k], dtype=np.float32),
                                 overlay_text=k, scale_min=0.0, scale_max=1.2,
                                 graph_size=imgui.ImVec2(width, 36))

    def _render_section(self, app: "App") -> None:
        if not imgui.collapsing_header("Render"):
            return
        s = app.settings
        ch, s.render_scale = imgui.slider_float("Render scale", s.render_scale, 0.25, 2.0)
        if ch:
            app.resize_targets()
        _, s.bloom_strength = imgui.slider_float("Bloom", s.bloom_strength, 0.0, 2.0)
        _, s.bloom_threshold = imgui.slider_float("Bloom threshold", s.bloom_threshold, 0.0, 3.0)
        _, s.exposure = imgui.slider_float("Exposure", s.exposure, 0.1, 4.0)
        _, s.vignette = imgui.slider_float("Vignette", s.vignette, 0.0, 1.0)
        _, s.grain = imgui.slider_float("Grain", s.grain, 0.0, 0.15)
        _, s.crossfade_seconds = imgui.slider_float("Crossfade", s.crossfade_seconds, 0.1, 5.0, "%.1f s")
        io = imgui.get_io()
        w, h = app.post.size
        imgui.text(f"{io.framerate:5.1f} fps   render {w}x{h}")
