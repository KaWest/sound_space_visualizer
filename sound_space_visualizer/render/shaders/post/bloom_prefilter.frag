#version 330
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_a;
uniform sampler2D u_b;
uniform float u_mix;
uniform vec2 u_texel;      // texel size of the full-res scene
uniform float u_threshold;
uniform float u_knee;

vec3 scene(vec2 uv) { return mix(texture(u_a, uv).rgb, texture(u_b, uv).rgb, u_mix); }

void main() {
    vec2 o = u_texel;
    vec3 c = scene(v_uv) * 4.0;
    c += scene(v_uv + vec2(-o.x, -o.y));
    c += scene(v_uv + vec2( o.x, -o.y));
    c += scene(v_uv + vec2(-o.x,  o.y));
    c += scene(v_uv + vec2( o.x,  o.y));
    c /= 8.0;
    c = min(c, vec3(64.0));  // tame fireflies
    // Soft-knee threshold
    float br = max(c.r, max(c.g, c.b));
    float soft = clamp(br - u_threshold + u_knee, 0.0, 2.0 * u_knee);
    soft = soft * soft / (4.0 * u_knee + 1e-5);
    float contrib = max(soft, br - u_threshold) / max(br, 1e-5);
    f_color = vec4(c * contrib, 1.0);
}
