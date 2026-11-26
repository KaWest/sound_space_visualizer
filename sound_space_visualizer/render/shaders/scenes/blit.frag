#version 330
// Upsample a lower-resolution scene render into the target, with a fade.
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_src;
uniform float u_gain;
void main() { f_color = vec4(texture(u_src, v_uv).rgb * u_gain, 1.0); }
