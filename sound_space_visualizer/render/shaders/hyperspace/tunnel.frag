#version 330
#include "lib/common.glsl"
#include "lib/noise.glsl"
// The hyperspace tunnel: mottled blue clouds and white streaks rushing past,
// built in cylindrical coordinates (angle, depth = k / radius).
in vec2 v_uv;
out vec4 f_color;
uniform float u_mix;
uniform float u_phase;      // integrated travel along the tunnel
uniform float u_twist;
uniform float u_turb;       // audio: bass
uniform float u_flicker;    // audio: onset
uniform vec3 u_color;

void main() {
    vec2 p = screen_coords(v_uv);
    float r = length(p);
    float a = atan(p.y, p.x);
    float depth = 0.35 / max(r, 1e-3);
    float z = depth + u_phase;

    float tw = a + u_twist * depth * 0.3 + sin(z * 0.7) * 0.25 * u_turb;
    vec2 ring = vec2(cos(tw), sin(tw));   // seamless around the tunnel

    float warp = fbm(vec3(ring * 1.5, z * 0.5 + u_time * 0.2), 3);
    vec3 q = vec3(ring * 3.0, z * 0.9) + (warp - 0.5) * (0.6 + 1.6 * u_turb);
    float cloud = fbm(q, 5);

    // Streaks: high frequency around the tunnel, low along it
    float streak = fbm(vec3(ring * 14.0, z * 0.25), 3);
    streak = pow(smoothstep(0.48, 0.85, streak), 2.0);

    vec3 col = u_color * pow(cloud, 2.2) * 1.5;
    col += mix(u_color, vec3(1.0), 0.6) * streak * 1.5 * (0.5 + cloud);

    // Occasional bright rings rushing past
    float band = pow(0.5 + 0.5 * sin(z * 2.5 + cloud * 5.0), 10.0);
    col += mix(u_color, vec3(1.0), 0.4) * band * 0.45;

    // Dark-ish throat with a soft glow at the far end
    col *= smoothstep(0.03, 0.45, r);
    col += mix(u_color, vec3(1.0), 0.35) * exp(-r * r * 220.0) * 0.9;
    col *= 1.0 + u_flicker * 1.3;
    f_color = vec4(col * u_mix, 1.0);
}
