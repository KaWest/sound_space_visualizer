#version 330
#include "lib/noise.glsl"
in vec3 v_normal;
in vec3 v_view;
in vec3 v_obj;
in float v_seed;
out vec4 f_color;
uniform vec3 u_sun;
uniform float u_sun_intensity;
uniform float u_fade_far;

void main() {
    vec3 n = normalize(v_normal);
    vec3 L = normalize(u_sun);
    vec3 base = mix(vec3(0.30, 0.28, 0.26), vec3(0.42, 0.33, 0.25), v_seed);
    base *= 0.6 + 0.5 * vnoise(v_obj * 3.0);
    float ndl = max(dot(n, L), 0.0);
    float rim = pow(1.0 - abs(dot(n, normalize(-v_view))), 4.0);
    vec3 col = base * (ndl * u_sun_intensity + 0.025) + vec3(0.9, 0.8, 0.7) * rim * ndl * 0.3;
    float dist = length(v_view);
    col *= smoothstep(u_fade_far, u_fade_far * 0.7, dist);   // emerge out of the dark
    f_color = vec4(col, 1.0);
}
