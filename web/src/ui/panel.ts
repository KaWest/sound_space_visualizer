// lil-gui control panel. Scene widgets are generated from each scene's Param list.

import GUI, { type Controller } from "lil-gui";
import type { AudioFeatures } from "../audio/analyzer";
import { SOURCES } from "../audio/analyzer";
import type { App } from "../main";
import type { Scene } from "../scenes/base";

const TRACE_LEN = 240;

export class ControlPanel {
  readonly gui: GUI;
  private sceneFolder!: GUI;
  private sceneState = { scene: "" };
  private sceneNames: string[];
  private sceneSelect!: Controller;
  private statusState = { status: "" };
  private audioState = { source: "", input: "" };
  private inputSelect: Controller | null = null;
  private spectrum: HTMLCanvasElement;
  private meters: HTMLDivElement;
  private fpsState = { fps: "" };
  private builtFor: Scene | null = null;
  private lastDom = 0;
  private frames = 0;
  private fpsT0 = performance.now();
  private traces = { level: [] as number[], bass: [] as number[], onset: [] as number[] };

  constructor(private app: App) {
    this.gui = new GUI({ title: "Sound Space Visualizer  (H to hide)", width: 330 });

    // --- scene selection
    const names = (this.sceneNames = app.manager.scenes.map((s, i) => `${i < app.nMainScenes ? i + 1 : 0}  ${s.name}`));
    this.sceneState.scene = names[app.manager.active];
    this.sceneSelect = this.gui.add(this.sceneState, "scene", names).name("Scene")
      .onChange((v: string) => app.manager.switch(names.indexOf(v)));
    this.gui.add(this.statusState, "status").name("Status").disable().listen();

    // --- audio
    const audio = this.gui.addFolder("Audio");
    audio.add(this.audioState, "source").name("Source").disable().listen();
    audio.add({ mic: () => void app.useMic() }, "mic").name("🎤  Use microphone");
    audio.add({ file: () => app.pickFile() }, "file").name("🎵  Play an audio file…");
    audio.add({ demo: () => app.useDemo() }, "demo").name("Demo beat (silent)");
    audio.add(app.audioSettings, "sensitivity", 0.2, 3, 0.01).name("Sensitivity").onChange(() => app.applyAudioSettings());
    audio.add(app.audioSettings, "gateDb", -90, -20, 1).name("Noise gate (dBFS)").onChange(() => app.applyAudioSettings())
      .domElement.title = "Input below this level is treated as silence";
    this.spectrum = document.createElement("canvas");
    this.spectrum.className = "ssv-spectrum";
    this.spectrum.width = 300;
    this.spectrum.height = 56;
    this.meters = document.createElement("div");
    this.meters.className = "ssv-meters";
    audio.$children.append(this.spectrum, this.meters);

    // --- render
    const render = this.gui.addFolder("Render").close();
    const s = app.settings;
    render.add(s, "renderScale", 0.25, 2, 0.05).name("Render scale").onChange(() => app.resize());
    render.add(s, "bloomStrength", 0, 2, 0.01).name("Bloom");
    render.add(s, "bloomThreshold", 0, 3, 0.01).name("Bloom threshold");
    render.add(s, "exposure", 0.1, 4, 0.01).name("Exposure");
    render.add(s, "vignette", 0, 1, 0.01).name("Vignette");
    render.add(s, "grain", 0, 0.15, 0.005).name("Grain");
    render.add(s, "crossfadeSeconds", 0.1, 5, 0.1).name("Crossfade (s)");
    render.add(this.fpsState, "fps").name("Frame rate").disable().listen();

    this.rebuildScene();
  }

  /** (Re)build the scene settings folder for the active scene. */
  rebuildScene(): void {
    const scene = this.app.manager.current;
    if (scene === this.builtFor) return;
    this.builtFor = scene;
    this.sceneFolder?.destroy();
    const folder = (this.sceneFolder = this.gui.addFolder(`${scene.name} settings`));
    // Keep the scene settings right under the scene selector
    this.gui.$children.insertBefore(folder.domElement, this.gui.folders[0].domElement);

    for (const p of scene.allParams()) {
      let c: Controller;
      const onChange = (v: unknown) => {
        scene.setValue(p.key, v as never);
        folder.controllersRecursive().forEach((x) => x.updateDisplay()); // presets change other values
      };
      switch (p.kind) {
        case "float":
          c = folder.add(scene.values, p.key, p.min, p.max, p.step ?? (p.max - p.min) / 200);
          break;
        case "bool":
          c = folder.add(scene.values, p.key);
          break;
        case "color":
          c = folder.addColor(scene.values, p.key);
          break;
        case "enum":
          c = folder.add(scene.values, p.key, Object.fromEntries(p.options.map((o, i) => [o, i])));
          break;
      }
      c.name(p.label).onChange(onChange).listen();
      if (p.tooltip) c.domElement.title = p.tooltip;
    }

    const mapping = folder.addFolder("Audio mapping").close();
    for (const m of Object.values(scene.modMap)) {
      const sub = mapping.addFolder(m.label).close();
      sub.add(m, "source", [...SOURCES]).name("Driven by");
      sub.add(m, "amount", 0, 3, 0.01).name("Amount");
      sub.add(m, "curve", 0.3, 3, 0.05).name("Curve").domElement.title = ">1: only strong signals count; <1: more sensitive";
    }
  }

  /** Per-frame: cheap bookkeeping; DOM updates are throttled. */
  update(audio: AudioFeatures): void {
    this.frames++;
    for (const k of ["level", "bass", "onset"] as const) {
      const t = this.traces[k];
      t.push(audio[k]);
      if (t.length > TRACE_LEN) t.shift();
    }
    const now = performance.now();
    if (now - this.lastDom < 66) return; // ~15 Hz
    this.lastDom = now;

    const mgr = this.app.manager;
    const names = this.sceneNames;
    if (this.sceneState.scene !== names[mgr.active]) {
      this.sceneState.scene = names[mgr.active];
      this.sceneSelect.updateDisplay();
    }
    this.rebuildScene();
    this.statusState.status = mgr.current.status ?? "—";
    const src = this.app.source;
    this.audioState.source = src.error ?? (src.suspectNoPermission ? "Input is silent: check microphone permission" : src.name);
    if (now - this.fpsT0 > 500) {
      const fps = (this.frames * 1000) / (now - this.fpsT0);
      this.fpsState.fps = `${fps.toFixed(1)} fps   ${this.app.post.size[0]}×${this.app.post.size[1]}`;
      this.frames = 0;
      this.fpsT0 = now;
    }
    if (this.gui._closed || this.gui.domElement.style.display === "none") return;
    this.drawSpectrum(audio);
    const bar = (v: number) => "█".repeat(Math.round(Math.min(v, 1) * 16)).padEnd(16, "·");
    const bpm = audio.beatConfidence > 0.3 ? `${audio.bpm.toFixed(1)} BPM` : "";
    this.meters.textContent =
      `level  ${bar(audio.level)}\nbass   ${bar(audio.bass)}\nmid    ${bar(audio.mid)}\ntreble ${bar(audio.treble)}\n` +
      `${audio.onset > 0.5 ? "ONSET " : "      "} ${audio.levelDb.toFixed(1)} dBFS  ${bpm}`;
  }

  private drawSpectrum(audio: AudioFeatures): void {
    const c = this.spectrum, g = c.getContext("2d")!;
    g.clearRect(0, 0, c.width, c.height);
    const n = audio.spectrum.length, bw = c.width / n;
    g.fillStyle = "#e6b400";
    audio.spectrum.forEach((v, i) => g.fillRect(i * bw + 1, c.height * (1 - v), bw - 2, c.height * v));
    // Feature traces
    const draw = (vals: number[], color: string) => {
      g.strokeStyle = color;
      g.beginPath();
      vals.forEach((v, i) => {
        const x = (i / TRACE_LEN) * c.width, y = c.height * (1 - Math.min(v, 1.2) / 1.2);
        i ? g.lineTo(x, y) : g.moveTo(x, y);
      });
      g.stroke();
    };
    draw(this.traces.level, "rgba(120,200,255,0.8)");
    draw(this.traces.onset, "rgba(255,255,255,0.6)");
  }

  setInputDevices(devices: { id: string; label: string }[], current: string | undefined): void {
    this.inputSelect?.destroy();
    if (!devices.length) return;
    const options = Object.fromEntries(devices.map((d) => [d.label, d.id]));
    this.audioState.input = current ?? devices[0].id;
    const audio = this.gui.folders.find((f) => f._title === "Audio")!;
    this.inputSelect = audio.add(this.audioState, "input", options).name("Input")
      .onChange((id: string) => void this.app.useMic(id));
  }

  toggle(): void {
    const el = this.gui.domElement;
    el.style.display = el.style.display === "none" ? "" : "none";
  }
}
