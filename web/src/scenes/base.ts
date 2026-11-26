// Scene interface, parameter definitions and audio modulation mapping.
// Subclasses declare `static sceneName`, `static params` and `static mods`.

import type { AudioFeatures, Source } from "../audio/analyzer";
import { emptyFeatures } from "../audio/analyzer";
import type { Gfx, HdrTarget } from "../gl/gfx";

export type ParamValue = number | boolean | number[];

interface ParamBase {
  key: string;
  label: string;
  tooltip?: string;
  onChange?: (scene: Scene, value: ParamValue) => void;
}
export type Param =
  | (ParamBase & { kind: "float"; default: number; min: number; max: number; step?: number; unit?: string })
  | (ParamBase & { kind: "bool"; default: boolean })
  | (ParamBase & { kind: "color"; default: [number, number, number] })
  | (ParamBase & { kind: "enum"; default: number; options: readonly string[] });

export const float = (key: string, label: string, def: number, min: number, max: number,
  extra: { tooltip?: string; step?: number; unit?: string } = {}): Param =>
  ({ kind: "float", key, label, default: def, min, max, ...extra });
export const bool = (key: string, label: string, def: boolean, tooltip?: string): Param =>
  ({ kind: "bool", key, label, default: def, tooltip });
export const color = (key: string, label: string, def: [number, number, number], tooltip?: string): Param =>
  ({ kind: "color", key, label, default: def, tooltip });
export const choice = (key: string, label: string, def: number, options: readonly string[],
  extra: { tooltip?: string; onChange?: Param["onChange"] } = {}): Param =>
  ({ kind: "enum", key, label, default: def, options, ...extra });

export interface ModTarget {
  source: Source;
  amount: number;
  curve: number; // exponent: >1 = only strong signals count, <1 = more sensitive
  label: string;
}
export const mod = (source: Source, amount: number, curve: number, label: string): ModTarget =>
  ({ source, amount, curve, label });

export const REACTIVITY = float("reactivity", "Audio reactivity", 1.0, 0, 2,
  { tooltip: "How strongly sound drives the scene" });

export abstract class Scene {
  static sceneName = "Scene";
  static params: Param[] = [];
  static mods: Record<string, ModTarget> = {};

  readonly gl: WebGL2RenderingContext;
  values: Record<string, ParamValue> = {};
  modMap: Record<string, ModTarget> = {};
  audio: AudioFeatures = emptyFeatures();
  time = 0;

  constructor(readonly gfx: Gfx) {
    this.gl = gfx.gl;
    for (const p of this.allParams()) {
      this.values[p.key] = Array.isArray(p.default) ? [...p.default] : p.default;
    }
    for (const [k, m] of Object.entries(this.cls.mods)) this.modMap[k] = { ...m };
  }

  get cls(): typeof Scene {
    return this.constructor as typeof Scene;
  }

  get name(): string {
    return this.cls.sceneName;
  }

  /** Optional one-line state shown in the panel. */
  get status(): string | null {
    return null;
  }

  allParams(): Param[] {
    return [...this.cls.params, REACTIVITY];
  }

  f(key: string): number {
    return this.values[key] as number;
  }
  b(key: string): boolean {
    return this.values[key] as boolean;
  }
  c(key: string): [number, number, number] {
    return this.values[key] as [number, number, number];
  }

  setValue(key: string, value: ParamValue): void {
    this.values[key] = value;
    this.allParams().find((p) => p.key === key)?.onChange?.(this, value);
  }

  mod(key: string): number {
    const m = this.modMap[key];
    const v = Math.max(this.audio[m.source] as number, 0);
    return m.amount * v ** m.curve * this.f("reactivity");
  }

  update(dt: number, audio: AudioFeatures): void {
    this.audio = audio;
    this.time += dt;
    this.onUpdate(dt);
  }

  protected onUpdate(_dt: number): void {}

  /** Scene-specific hotkeys. Return true if handled. */
  onKey(_key: string): boolean {
    return false;
  }

  abstract render(target: HdrTarget): void;

  release(): void {}
}
