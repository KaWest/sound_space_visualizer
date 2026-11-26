import { AudioTestScene } from "./audioTest";
import { AuroraScene } from "./aurora";
import type { Scene } from "./base";
import { BlackHoleScene } from "./blackhole";
import { HyperspaceScene } from "./hyperspace";
import { InterplanetaryScene } from "./interplanetary";
import { InterstellarScene } from "./interstellar";
import type { Gfx } from "../gl/gfx";

type SceneCtor = new (gfx: Gfx) => Scene;

/** Order defines hotkeys 1..5. */
export const SCENE_CLASSES: SceneCtor[] = [
  HyperspaceScene,
  AuroraScene,
  InterplanetaryScene,
  InterstellarScene,
  BlackHoleScene,
];
/** Hotkey 0. */
export const DEBUG_SCENES: SceneCtor[] = [AudioTestScene];
