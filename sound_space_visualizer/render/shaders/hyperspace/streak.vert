#version 330
// Star streaks: each star is a quad stretched between where it is (head) and
// where it was one "shutter" ago (tail). Perspective makes streaks radiate
// from the vanishing point.

in vec2 in_corner;   // x: 0 = tail, 1 = head; y: -1/+1 across the streak
in vec3 in_pos;      // x, y in the cylinder; z in [-depth, 0]
in float in_seed;

uniform mat4 u_proj;
uniform vec2 u_resolution;
uniform float u_travel;    // distance travelled so far (wraps the field)
uniform float u_depth;     // field depth
uniform float u_length;    // streak length in world units
uniform float u_alpha;
uniform float u_width;     // base width in pixels
uniform vec3 u_tint;

out float v_along;
out float v_side;
out vec3 v_color;

vec2 to_pixels(vec3 p) {
    vec4 c = u_proj * vec4(p, 1.0);
    return (c.xy / c.w * 0.5 + 0.5) * u_resolution;
}

void main() {
    float near = 0.5;
    float z = mod(in_pos.z + u_travel, u_depth - near) - u_depth;   // [-depth, -near]
    vec3 head = vec3(in_pos.xy, z);
    vec3 tail = head - vec3(0.0, 0.0, u_length);

    vec2 ph = to_pixels(head);
    vec2 pt = to_pixels(tail);
    vec2 d = ph - pt;
    float len_px = length(d);
    d = len_px > 1e-3 ? d / len_px : vec2(1.0, 0.0);
    vec2 n = vec2(-d.y, d.x);

    // Fade in at the far end, out just before passing the camera
    // Distant stars are dim so the vanishing point does not clump into a blob
    float fade = smoothstep(-u_depth, -u_depth * 0.75, z) * smoothstep(-near, -near * 6.0, z);
    fade *= mix(0.15, 1.0, smoothstep(-u_depth * 0.8, -u_depth * 0.15, z));
    float bright = (0.4 + 1.6 * in_seed * in_seed) * fade * u_alpha;
    float width = u_width * (0.7 + 0.8 * in_seed) * (1.0 + 2.0 / max(-z, 1.0));
    // Long streaks spread their light over more pixels
    bright *= mix(1.0, 0.45, clamp(len_px / 400.0, 0.0, 1.0));

    vec2 pix = mix(pt, ph, in_corner.x) + n * in_corner.y * width + d * (in_corner.x * 2.0 - 1.0) * width;
    gl_Position = vec4(pix / u_resolution * 2.0 - 1.0, 0.0, 1.0);
    v_along = in_corner.x;
    v_side = in_corner.y;
    v_color = u_tint * bright * 3.0;
}
