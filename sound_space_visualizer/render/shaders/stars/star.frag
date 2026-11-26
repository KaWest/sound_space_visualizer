#version 330
in vec2 v_px;
in float v_sigma;
in float v_spike;
in float v_spike_len;
in vec3 v_color;
out vec4 f_color;

void main() {
    float r2 = dot(v_px, v_px);
    float core = exp(-r2 / (v_sigma * v_sigma));
    float spikes = 0.0;
    if (v_spike > 0.01) {
        vec2 a = abs(v_px);
        float w = 0.35 * v_sigma;
        float sx = exp(-a.y * a.y / (w * w)) * pow(max(1.0 - a.x / v_spike_len, 0.0), 3.0);
        float sy = exp(-a.x * a.x / (w * w)) * pow(max(1.0 - a.y / v_spike_len, 0.0), 3.0);
        spikes = (sx + sy) * 0.25 * v_spike;
    }
    f_color = vec4(v_color * (core + spikes), 1.0);
}
