// Entry point: wires audio -> analyzer -> scenes -> post-processing -> canvas + panel.
//
// URL parameters (mirror the Python command-line flags):
//   ?scene=1..5 (0 = audio test)   ?set=key=value (repeatable)   ?noui   ?audio=demo|silent

import { AudioAnalyzer, FFT_SIZE } from "./audio/analyzer";
import { type AudioSource, DemoSource, FileSource, listInputDevices, MicSource, SilentSource } from "./audio/sources";
import { Gfx } from "./gl/gfx";
import { defaultRenderSettings, PostProcessor } from "./gl/post";
import type { ParamValue, Scene } from "./scenes/base";
import { DEBUG_SCENES, SCENE_CLASSES } from "./scenes";
import { SceneManager } from "./scenes/manager";
import { ControlPanel } from "./ui/panel";

export class App {
  readonly gl: WebGL2RenderingContext;
  readonly gfx: Gfx;
  readonly settings = defaultRenderSettings();
  readonly post: PostProcessor;
  readonly manager: SceneManager;
  readonly nMainScenes = SCENE_CLASSES.length;
  readonly audioSettings = { sensitivity: 1.0, gateDb: -60 };
  source: AudioSource;
  analyzer: AudioAnalyzer;
  panel: ControlPanel | null = null;
  private last = 0;
  private screenshotRequested = false;
  private statusTimer = 0;

  constructor(readonly canvas: HTMLCanvasElement, params: URLSearchParams) {
    const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, depth: false, powerPreference: "high-performance" });
    if (!gl) throw new Error("This browser does not support WebGL2.");
    this.gl = gl;
    this.gfx = new Gfx(gl);
    this.post = new PostProcessor(this.gfx, this.renderSize());
    const scenes = [...SCENE_CLASSES, ...DEBUG_SCENES].map((C) => new C(this.gfx));
    this.manager = new SceneManager(scenes, this.post, this.settings);

    const start = Number(params.get("scene") ?? 1);
    this.manager.active = start === 0 ? scenes.length - 1 : Math.min(Math.max(start, 1), 5) - 1;
    for (const item of params.getAll("set")) this.applyOverride(this.manager.current, item);

    this.source = params.get("audio") === "silent" ? new SilentSource() : new DemoSource();
    this.analyzer = this.makeAnalyzer();

    if (!params.has("noui")) this.panel = new ControlPanel(this);
    this.resize();
    window.addEventListener("resize", () => this.resize());
    window.addEventListener("keydown", (e) => this.onKey(e));
    this.setupDrop();
    canvas.addEventListener("webglcontextlost", (e) => {
      e.preventDefault();
      showError("The graphics context was lost. Reload the page to continue.");
    });
    this.status("Playing the silent demo beat. Open Audio in the panel to use your microphone or a music file.", 6000);
  }

  private applyOverride(scene: Scene, item: string): void {
    const [key, raw = ""] = item.split("=");
    const cur = scene.values[key];
    if (cur === undefined) {
      console.warn(`Unknown parameter ${key} for ${scene.name}. Options: ${Object.keys(scene.values).join(", ")}`);
      return;
    }
    let v: ParamValue;
    if (typeof cur === "boolean") v = ["1", "true", "yes", "on"].includes(raw.toLowerCase());
    else if (Array.isArray(cur)) v = raw.split(",").map(Number);
    else v = Number(raw);
    scene.setValue(key, v);
  }

  // --- audio ---------------------------------------------------------------
  private makeAnalyzer(): AudioAnalyzer {
    const a = new AudioAnalyzer(this.source.sampleRate);
    a.sensitivity = this.audioSettings.sensitivity;
    a.gateDb = this.audioSettings.gateDb;
    return a;
  }

  applyAudioSettings(): void {
    this.analyzer.sensitivity = this.audioSettings.sensitivity;
    this.analyzer.gateDb = this.audioSettings.gateDb;
  }

  private setSource(src: AudioSource): void {
    this.source.stop();
    this.source = src;
    this.analyzer = this.makeAnalyzer();
  }

  async useMic(deviceId?: string): Promise<void> {
    try {
      const mic = await MicSource.create(deviceId);
      this.setSource(mic);
      this.status(`Listening: ${mic.name.replace("Mic: ", "")}`);
      this.panel?.setInputDevices(await listInputDevices(), mic.deviceId);
    } catch (e) {
      const msg = e instanceof DOMException && e.name === "NotAllowedError"
        ? "Microphone access was blocked. Allow it in the browser's site settings and try again."
        : `Microphone unavailable: ${(e as Error).message}`;
      this.status(msg, 8000);
    }
  }

  async useFile(file: File): Promise<void> {
    try {
      this.setSource(await FileSource.create(file));
      this.status(`Playing ${file.name}`);
    } catch (e) {
      this.status(`Could not play ${file.name}: ${(e as Error).message}`, 8000);
    }
  }

  useDemo(): void {
    this.setSource(new DemoSource());
    this.status("Demo beat (silent)");
  }

  pickFile(): void {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = "audio/*";
    input.onchange = () => input.files?.[0] && void this.useFile(input.files[0]);
    input.click();
  }

  private setupDrop(): void {
    window.addEventListener("dragover", (e) => e.preventDefault());
    window.addEventListener("drop", (e) => {
      e.preventDefault();
      const f = e.dataTransfer?.files?.[0];
      if (f) void this.useFile(f);
    });
  }

  // --- sizing --------------------------------------------------------------
  private renderSize(): [number, number] {
    // Scale relative to CSS pixels, not the (Retina) device pixels
    const w = this.canvas.clientWidth || window.innerWidth;
    const h = this.canvas.clientHeight || window.innerHeight;
    return [Math.round(w * this.settings.renderScale), Math.round(h * this.settings.renderScale)];
  }

  resize(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.round(this.canvas.clientWidth * dpr);
    this.canvas.height = Math.round(this.canvas.clientHeight * dpr);
    this.post.resize(this.renderSize());
  }

  // --- frame ---------------------------------------------------------------
  frame(nowMs: number): void {
    const dt = this.last ? Math.min((nowMs - this.last) / 1000, 0.25) : 1 / 60;
    this.last = nowMs;
    const audio = this.analyzer.process(this.source.readLatest(FFT_SIZE), dt);
    this.gfx.updateAudio(audio);
    this.manager.update(dt, audio);
    const mix = this.manager.render();
    this.post.apply([this.canvas.width, this.canvas.height], mix, nowMs / 1000, this.settings);
    if (this.screenshotRequested) {
      this.screenshotRequested = false;
      this.saveScreenshot();
    }
    this.panel?.update(audio);
  }

  private saveScreenshot(): void {
    // Called right after drawing, so the drawing buffer still holds this frame
    this.canvas.toBlob((blob) => {
      if (!blob) return;
      const a = document.createElement("a");
      const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
      a.download = `${stamp}-${this.manager.current.name.replace(/ /g, "_")}.png`;
      a.href = URL.createObjectURL(blob);
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    });
  }

  // --- input ---------------------------------------------------------------
  private onKey(e: KeyboardEvent): void {
    const t = e.target as HTMLElement;
    if (t && (t.tagName === "INPUT" || t.tagName === "SELECT" || t.tagName === "TEXTAREA")) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k >= "0" && k <= "5") {
      const n = Number(k);
      this.manager.switch(n === 0 ? this.manager.scenes.length - 1 : n - 1);
    } else if (k === "h") {
      this.panel?.toggle();
    } else if (k === "f") {
      if (document.fullscreenElement) void document.exitFullscreen();
      else void document.documentElement.requestFullscreen();
    } else if (k === "s") {
      this.screenshotRequested = true;
    } else if (this.manager.current.onKey(e.key)) {
      e.preventDefault();
    } else {
      return;
    }
    e.preventDefault();
  }

  status(text: string, ms = 3500): void {
    const el = document.getElementById("status")!;
    el.textContent = text;
    el.classList.remove("hidden");
    clearTimeout(this.statusTimer);
    this.statusTimer = window.setTimeout(() => el.classList.add("hidden"), ms);
  }
}

function showError(msg: string): void {
  const el = document.getElementById("error")!;
  el.textContent = msg;
  el.style.display = "grid";
}

function boot(): void {
  try {
    const app = new App(document.getElementById("view") as HTMLCanvasElement, new URLSearchParams(location.search));
    (window as unknown as { ssv: App }).ssv = app; // handy from the devtools console
    const loop = (t: number) => {
      app.frame(t);
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  } catch (e) {
    console.error(e);
    showError(`Could not start: ${(e as Error).message}`);
  }
}

boot();
