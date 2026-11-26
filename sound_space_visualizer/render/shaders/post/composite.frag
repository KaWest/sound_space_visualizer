#version 330
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_a;
uniform sampler2D u_b;
uniform sampler2D u_bloom;
uniform float u_mix;
uniform float u_bloom_strength;
uniform float u_exposure;
uniform float u_vignette;
uniform float u_grain;
uniform float u_time;

// ACES filmic fit (Narkowicz 2015)
vec3 aces(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

float hash12(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }

void main() {
    vec3 c = mix(texture(u_a, v_uv).rgb, texture(u_b, v_uv).rgb, u_mix);
    c += texture(u_bloom, v_uv).rgb * u_bloom_strength;
    c *= u_exposure;
    c = aces(c);
    vec2 d = v_uv - 0.5;
    c *= 1.0 - u_vignette * dot(d, d) * 2.5;
    c = pow(c, vec3(1.0 / 2.2));
    // Grain doubles as dithering against banding in dark gradients.
    float n = hash12(gl_FragCoord.xy + fract(u_time * 7.13) * 1000.0) - 0.5;
    c += n * (u_grain + 1.0 / 255.0);
    f_color = vec4(c, 1.0);
}
