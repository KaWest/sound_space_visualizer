const float PI = 3.14159265359;
const float TAU = 6.28318530718;

uniform float u_time;
uniform vec2 u_resolution;
uniform sampler2D u_spectrum;   // 32 log-spaced bands, 0..1

float spectrum(float x) { return texture(u_spectrum, vec2(clamp(x, 0.0, 1.0), 0.5)).r; }

// Aspect-correct coordinates centred on the screen, y in [-0.5, 0.5].
vec2 screen_coords(vec2 uv) { return (uv - 0.5) * vec2(u_resolution.x / u_resolution.y, 1.0); }

#include "lib/color.glsl"
