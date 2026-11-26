// Shared GPU helpers: shader loading (shared GLSL with the Python app), programs
// with cached uniforms, fullscreen passes, HDR render targets, audio texture.

import type { AudioFeatures } from "../audio/analyzer";
import { N_BANDS } from "../audio/analyzer";

// The shaders are the Python app's files, imported as raw strings at build time.
const RAW = import.meta.glob("../../../sound_space_visualizer/render/shaders/**/*.{glsl,vert,frag}", {
  query: "?raw",
  import: "default",
  eager: true,
}) as Record<string, string>;
const PREFIX = "../../../sound_space_visualizer/render/shaders/";
const SHADERS: Record<string, string> = {};
for (const [path, src] of Object.entries(RAW)) SHADERS[path.slice(PREFIX.length)] = src;

const INCLUDE_RE = /^\s*#include\s+"([^"]+)"\s*$/gm;
export const SPECTRUM_UNIT = 15;

/** Expand #include (with include guard) and convert desktop GLSL 330 to GLSL ES 3.00. */
export function loadShaderSource(name: string, defines: Record<string, string | number> = {}): string {
  const seen = new Set<string>();
  const expand = (rel: string): string => {
    if (seen.has(rel)) return "";
    seen.add(rel);
    const text = SHADERS[rel];
    if (text === undefined) throw new Error(`Shader not found: ${rel}`);
    return text.replace(INCLUDE_RE, (_m, inc: string) => expand(inc));
  };
  const src = expand(name);
  const nl = src.indexOf("\n");
  const versionLine = src.slice(0, nl).trim();
  if (!versionLine.startsWith("#version")) throw new Error(`${name}: first line must be #version`);
  const header = [
    "#version 300 es",
    "precision highp float;",
    "precision highp int;",
    "precision highp sampler2D;",
    ...Object.entries(defines).map(([k, v]) => `#define ${k} ${v}`),
  ].join("\n");
  return `${header}\n${src.slice(nl + 1)}`;
}

type UniformValue = number | boolean | ArrayLike<number>;

interface UniformInfo {
  loc: WebGLUniformLocation;
  type: number;
  size: number;
}

export class Program {
  private static current: WebGLProgram | null = null;
  readonly program: WebGLProgram;
  private uniforms = new Map<string, UniformInfo>();

  constructor(private gl: WebGL2RenderingContext, vs: string, fs: string, label: string) {
    const compile = (type: number, src: string) => {
      const sh = gl.createShader(type)!;
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(sh);
        throw new Error(`${label} (${type === gl.VERTEX_SHADER ? "vertex" : "fragment"}):\n${log}`);
      }
      return sh;
    };
    const p = gl.createProgram()!;
    gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(`${label} link:\n${gl.getProgramInfoLog(p)}`);
    this.program = p;
    const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) as number;
    for (let i = 0; i < n; i++) {
      const info = gl.getActiveUniform(p, i)!;
      const name = info.name.replace(/\[0\]$/, "");
      const loc = gl.getUniformLocation(p, info.name);
      if (loc) this.uniforms.set(name, { loc, type: info.type, size: info.size });
    }
  }

  use(): void {
    if (Program.current !== this.program) {
      this.gl.useProgram(this.program);
      Program.current = this.program;
    }
  }

  has(name: string): boolean {
    return this.uniforms.has(name);
  }

  /** Set a uniform if the compiler kept it (unused uniforms are optimized away). */
  set(name: string, value: UniformValue): void {
    const u = this.uniforms.get(name);
    if (!u) return;
    this.use();
    const gl = this.gl;
    const v = typeof value === "boolean" ? (value ? 1 : 0) : value;
    switch (u.type) {
      case gl.FLOAT:
        typeof v === "number" ? gl.uniform1f(u.loc, v) : gl.uniform1fv(u.loc, v as Float32List);
        break;
      case gl.FLOAT_VEC2: gl.uniform2fv(u.loc, v as Float32List); break;
      case gl.FLOAT_VEC3: gl.uniform3fv(u.loc, v as Float32List); break;
      case gl.FLOAT_VEC4: gl.uniform4fv(u.loc, v as Float32List); break;
      case gl.FLOAT_MAT3: gl.uniformMatrix3fv(u.loc, false, v as Float32List); break;
      case gl.FLOAT_MAT4: gl.uniformMatrix4fv(u.loc, false, v as Float32List); break;
      case gl.INT:
      case gl.BOOL:
      case gl.SAMPLER_2D:
        typeof v === "number" ? gl.uniform1i(u.loc, v) : gl.uniform1iv(u.loc, v as Int32List);
        break;
      default:
        throw new Error(`Unsupported uniform type for ${name}`);
    }
  }
}

export class HdrTarget {
  readonly texture: WebGLTexture;
  readonly fbo: WebGLFramebuffer;
  private depth: WebGLRenderbuffer | null = null;

  constructor(private gl: WebGL2RenderingContext, readonly width: number, readonly height: number, depth = true) {
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA16F, width, height);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    this.texture = tex;
    this.fbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    if (depth) {
      this.depth = gl.createRenderbuffer()!;
      gl.bindRenderbuffer(gl.RENDERBUFFER, this.depth);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, width, height);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.depth);
    }
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    if (status !== gl.FRAMEBUFFER_COMPLETE) throw new Error(`HDR framebuffer incomplete (0x${status.toString(16)})`);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  get size(): [number, number] {
    return [this.width, this.height];
  }

  /** Bind as the render target and set the viewport. */
  use(): void {
    this.gl.bindFramebuffer(this.gl.FRAMEBUFFER, this.fbo);
    this.gl.viewport(0, 0, this.width, this.height);
  }

  bindTexture(unit: number): void {
    this.gl.activeTexture(this.gl.TEXTURE0 + unit);
    this.gl.bindTexture(this.gl.TEXTURE_2D, this.texture);
  }

  release(): void {
    const gl = this.gl;
    gl.deleteFramebuffer(this.fbo);
    gl.deleteTexture(this.texture);
    if (this.depth) gl.deleteRenderbuffer(this.depth);
  }
}

export class Gfx {
  private emptyVao: WebGLVertexArrayObject;
  private spectrumTex: WebGLTexture;

  constructor(readonly gl: WebGL2RenderingContext) {
    if (!gl.getExtension("EXT_color_buffer_float") && !gl.getExtension("EXT_color_buffer_half_float")) {
      throw new Error("This browser cannot render to floating-point textures (EXT_color_buffer_float).");
    }
    this.emptyVao = gl.createVertexArray()!;
    this.spectrumTex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.spectrumTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, N_BANDS, 1, 0, gl.RED, gl.FLOAT, new Float32Array(N_BANDS));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  }

  program(frag: string, vert = "fullscreen.vert", defines: Record<string, string | number> = {}): Program {
    const p = new Program(this.gl, loadShaderSource(vert, defines), loadShaderSource(frag, defines), `${vert} + ${frag}`);
    p.use();
    p.set("u_spectrum", SPECTRUM_UNIT);
    return p;
  }

  fullscreen(p: Program): void {
    const gl = this.gl;
    p.use();
    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  updateAudio(audio: AudioFeatures): void {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + SPECTRUM_UNIT);
    gl.bindTexture(gl.TEXTURE_2D, this.spectrumTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, N_BANDS, 1, gl.RED, gl.FLOAT, audio.spectrum);
  }

  /** Static buffer helper. */
  buffer(data: ArrayBufferView, usage: number = WebGL2RenderingContext.STATIC_DRAW): WebGLBuffer {
    const gl = this.gl;
    const b = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, data as ArrayBufferView<ArrayBuffer>, usage);
    return b;
  }

  /**
   * Build a VAO from (buffer, layout) pairs. Layout entries are [attribute name, float count];
   * a buffer flagged `instanced` advances once per instance.
   */
  vao(p: Program, sources: { buffer: WebGLBuffer; attrs: [string, number][]; instanced?: boolean }[]): WebGLVertexArrayObject {
    const gl = this.gl;
    const vao = gl.createVertexArray()!;
    gl.bindVertexArray(vao);
    for (const src of sources) {
      gl.bindBuffer(gl.ARRAY_BUFFER, src.buffer);
      const stride = src.attrs.reduce((s, [, n]) => s + n, 0) * 4;
      let offset = 0;
      for (const [name, n] of src.attrs) {
        const loc = gl.getAttribLocation(p.program, name);
        if (loc >= 0) {
          gl.enableVertexAttribArray(loc);
          gl.vertexAttribPointer(loc, n, gl.FLOAT, false, stride, offset);
          gl.vertexAttribDivisor(loc, src.instanced ? 1 : 0);
        }
        offset += n * 4;
      }
    }
    gl.bindVertexArray(null);
    return vao;
  }
}
