import { defineConfig } from "vite";

// The GLSL shaders are shared with the Python app: they live in
// ../sound_space_visualizer/render/shaders and are imported as raw strings.
export default defineConfig({
  base: "./",
  server: { fs: { allow: [".."] } },
  build: { target: "es2022" },
});
