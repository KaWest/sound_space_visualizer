#version 330
#include "lib/common.glsl"
#include "lib/noise.glsl"
// Diagnostic scene: shows every audio feature at once.
in vec2 v_uv;
out vec4 f_color;
uniform float u_pulse;    // bass
uniform float u_flash;    // onset
uniform float u_shimmer;  // treble
uniform float u_swirl;    // mid
uniform float u_hue;      // centroid
uniform float u_beat;     // beat phase

void main() {
    vec2 p = screen_coords(v_uv);
    float r = length(p);
    float a = atan(p.y, p.x);
    float ang01 = fract(a / TAU + 0.25);

    // Faint nebula background, swirled by mids
    vec2 q = p * 2.0;
    float n = fbm(vec3(q + vec2(u_time * 0.02), u_time * 0.03 + u_swirl * 0.5), 5);
    vec3 col = hsv2rgb(vec3(0.62 + u_hue * 0.3, 0.6, 1.0)) * pow(n, 3.0) * 0.06;

    // Background stars, twinkling with treble
    vec2 g = p * 60.0;
    vec2 cell = floor(g);
    float h = hash12(cell);
    float star = step(0.97, h) * smoothstep(0.25, 0.0, length(fract(g) - hash22(cell)));
    float tw = 0.6 + 0.4 * sin(u_time * 10.0 * h + h * 50.0) * u_shimmer * 2.0;
    col += star * tw * vec3(0.9, 0.95, 1.0) * 1.5;

    // Spectrum ring, mirrored left/right (bass at top)
    float band = abs(ang01 * 2.0 - 1.0);
    float s = spectrum(band);
    float base = 0.22 + 0.05 * u_pulse;
    float d = abs(r - (base + s * 0.16));
    vec3 ring_col = hsv2rgb(vec3(u_hue * 0.4 + band * 0.35 + 0.55, 0.65, 1.0));
    col += ring_col * (0.003 / (d + 0.0025)) * (0.4 + s);

    // Core pulses with bass; beat phase draws an expanding ripple
    col += vec3(1.0, 0.55, 0.25) * smoothstep(base, 0.0, r) * (0.2 + 2.5 * u_pulse);
    float ripple = abs(r - (base + u_beat * 0.4));
    col += vec3(0.6, 0.8, 1.0) * (0.0015 / (ripple + 0.002)) * (1.0 - u_beat) * 0.6;

    // Onset flash
    col += vec3(0.7, 0.8, 1.0) * u_flash * 0.4 * smoothstep(0.9, 0.0, r);
    f_color = vec4(col, 1.0);
}
