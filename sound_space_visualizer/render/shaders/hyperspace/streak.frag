#version 330
in float v_along;
in float v_side;
in vec3 v_color;
out vec4 f_color;
void main() {
    float across = exp(-v_side * v_side * 4.0);
    float along = pow(mix(0.08, 1.0, clamp(v_along, 0.0, 1.0)), 1.6);  // bright head, fading tail
    f_color = vec4(v_color * across * along, 1.0);
}
