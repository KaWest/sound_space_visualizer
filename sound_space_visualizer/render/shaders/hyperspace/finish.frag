#version 330
// Radial (zoom) blur towards the vanishing point, camera shake and the jump flash.
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_src;
uniform float u_blur;
uniform float u_flash;
uniform vec2 u_shake;

void main() {
    vec2 center = vec2(0.5);
    vec2 uv = v_uv + u_shake;
    vec3 c;
    if (u_blur < 0.001) {
        c = texture(u_src, uv).rgb;
    } else {
        vec2 dir = uv - center;
        vec3 acc = vec3(0.0);
        float wsum = 0.0;
        for (int i = 0; i < 16; i++) {
            float t = float(i) / 15.0;
            float w = 1.0 - 0.6 * t;
            acc += texture(u_src, center + dir * (1.0 - u_blur * t)).rgb * w;
            wsum += w;
        }
        c = acc / wsum;
    }
    c += vec3(0.85, 0.92, 1.0) * u_flash;
    f_color = vec4(c, 1.0);
}
