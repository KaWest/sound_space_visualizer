#version 330
#include "lib/common.glsl"
#include "lib/noise.glsl"
#include "lib/relativity.glsl"
// Faint Milky Way band along a great circle, with dark dust lanes.
in vec2 v_uv;
out vec4 f_color;
uniform mat3 u_inv_view;   // view -> world rotation
uniform float u_tan_half_fov;
uniform float u_beta;
uniform float u_intensity;
uniform vec3 u_band_normal;

void main() {
    vec2 p = (v_uv * 2.0 - 1.0) * vec2(u_resolution.x / u_resolution.y, 1.0) * u_tan_half_fov;
    vec3 dir_view = normalize(vec3(p, -1.0));
    vec3 rest = unaberrate(dir_view, u_beta);
    float D = doppler(rest, u_beta);
    vec3 dir = u_inv_view * rest;

    float h = dot(dir, u_band_normal);              // height above the galactic plane
    // Warp the height a little so the band edges are ragged, not a clean stripe.
    h += (fbm(dir * 4.0 + 11.0, 4) - 0.5) * 0.08;
    float body = exp(-h * h / 0.010);
    float core = exp(-h * h / 0.0022);
    float clouds = fbm(dir * 7.0, 6);
    float fine = fbm(dir * 40.0 + 3.0, 4);
    // Unresolved star clouds: dense sub-pixel speckle, stronger near the plane
    vec3 cell = floor(dir * 900.0);
    float speckle = step(0.93, hash13(cell)) * hash13(cell + 7.0);
    float dust = smoothstep(0.48, 0.72, fbm(dir * 12.0 + vec3(5.2, 1.3, 7.7), 5)) * exp(-h * h / 0.0015);
    float glow = body * (0.25 + 1.1 * clouds * clouds) * (0.45 + 1.1 * fine * fine)
               + core * 0.7 * clouds
               + speckle * body * 3.0;
    glow *= 1.0 - 0.9 * dust;

    vec3 col = mix(vec3(0.55, 0.6, 0.8), vec3(1.0, 0.85, 0.65), core) * glow;
    // Blueshift ahead / redshift behind, as a gentle tint
    col *= mix(vec3(1.25, 0.9, 0.7), vec3(0.75, 0.9, 1.3), clamp((D - 0.5) / 2.0, 0.0, 1.0)) * clamp(D * D, 0.0, 8.0);
    f_color = vec4(col * u_intensity * 0.05, 1.0);
}
