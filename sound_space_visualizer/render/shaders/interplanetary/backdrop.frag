#version 330
#include "lib/common.glsl"
#include "lib/noise.glsl"
// Faint nebula clouds and the sun with its glare.
in vec2 v_uv;
out vec4 f_color;
uniform mat3 u_inv_view;
uniform vec2 u_tan_half_fov;  // x, y
uniform vec3 u_sun_world;
uniform float u_sun_intensity;
uniform float u_hue;
uniform float u_nebula;

void main() {
    vec2 p = (v_uv * 2.0 - 1.0) * u_tan_half_fov;
    vec3 dir = u_inv_view * normalize(vec3(p, -1.0));
    vec3 col = vec3(0.0);
    if (u_nebula > 0.0) {
        float n = fbm(dir * 2.2 + vec3(0.0, 0.0, u_time * 0.002), 5);
        float m = fbm(dir * 4.5 + n * 1.6, 5);
        col += hsv2rgb(vec3(u_hue, 0.6, 1.0)) * pow(m, 3.5) * 0.06;
        col += hsv2rgb(vec3(u_hue + 0.12, 0.5, 1.0)) * pow(n, 4.0) * 0.04;
        col *= u_nebula;
    }
    float cs = dot(dir, normalize(u_sun_world));
    vec3 sun = vec3(1.0, 0.92, 0.8);
    col += sun * (exp((cs - 1.0) * 6000.0) * 60.0     // disc
                + exp((cs - 1.0) * 900.0) * 0.8      // corona
                + exp((cs - 1.0) * 12.0) * 0.03)     // wide glare
           * u_sun_intensity / 1.35;
    f_color = vec4(col, 1.0);
}
