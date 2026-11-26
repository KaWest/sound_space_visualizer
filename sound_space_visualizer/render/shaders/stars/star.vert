#version 330
#include "lib/color.glsl"
#include "lib/noise.glsl"
#include "lib/relativity.glsl"

in vec2 in_corner;   // quad corner, -1..1
in vec4 in_pos;      // xyz: direction (far) or position (local); w: 1 = local
in float in_flux;
in float in_temp;
in float in_seed;

uniform mat4 u_view;
uniform mat4 u_proj;
uniform vec3 u_cam;
uniform float u_box;
uniform vec2 u_resolution;
uniform float u_time;
uniform float u_brightness;
uniform float u_twinkle;
uniform float u_beta;
uniform float u_flare_ids[4];
uniform float u_flare_amounts[4];

out vec2 v_px;          // offset from star centre, in pixels
out float v_sigma;      // gaussian core radius, pixels
out float v_spike;      // diffraction spike strength
out float v_spike_len;  // spike length, pixels
out vec3 v_color;       // HDR peak colour

void main() {
    vec3 rel;
    float flux = in_flux;
    float fade = 1.0;
    if (in_pos.w > 0.5) {
        // Wrap the box around the camera for infinite travel.
        rel = mod(in_pos.xyz - u_cam + 0.5 * u_box, u_box) - 0.5 * u_box;
        float d = length(rel);
        flux /= max(d * d, 0.25);
        fade = smoothstep(0.5 * u_box, 0.38 * u_box, d);   // hide the wrap seam
    } else {
        rel = in_pos.xyz;
    }
    vec3 dir = normalize(mat3(u_view) * rel);

    // Relativistic aberration and Doppler shift
    float D = doppler(dir, u_beta);
    dir = aberrate(dir, u_beta);
    float temp = in_temp * D;
    flux *= clamp(D * D * D, 0.0, 40.0);

    // Twinkle (scintillation-style flicker, driven by audio)
    float tw = vnoise(vec2(u_time * (3.0 + 5.0 * in_seed), in_seed * 91.0));
    flux *= max(1.0 + u_twinkle * (tw - 0.5) * 2.0, 0.0);

    // Audio-triggered flares on selected stars
    float flare = 0.0;
    for (int i = 0; i < 4; i++) {
        if (abs(float(gl_InstanceID) - u_flare_ids[i]) < 0.5) flare = max(flare, u_flare_amounts[i]);
    }
    flux *= 1.0 + 12.0 * flare;
    flux *= u_brightness * fade;

    // Faint stars stay ~1.2 px and dim; bright ones grow slowly and saturate into bloom.
    float sigma = 1.0 + 1.6 * sqrt(max(flux, 0.0));
    sigma = min(sigma, 9.0);
    float peak = flux * 4.0 / (sigma * sigma) + flux * 0.15;
    float spike = smoothstep(1.2, 6.0, flux) * 0.8 + flare;
    float spike_len = min(sigma * (5.0 + 6.0 * min(flux, 8.0) / 8.0) * (1.0 + flare), 90.0);
    float extent = max(3.0 * sigma, spike > 0.01 ? spike_len : 0.0);

    // Hide stars that are behind the camera or too faint to matter.
    if (dir.z > -0.02 || flux < 0.0008) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }
    vec4 clip = u_proj * vec4(dir, 1.0);
    clip.xy += in_corner * extent * 2.0 / u_resolution * clip.w;
    gl_Position = clip;

    // Real stars look mostly white; keep only a hint of blackbody colour.
    vec3 bb = blackbody(temp);
    bb /= max(max(bb.r, bb.g), bb.b);
    v_color = mix(vec3(1.0), bb, 0.55) * peak;
    v_px = in_corner * extent;
    v_sigma = sigma;
    v_spike = spike;
    v_spike_len = spike_len;
}
