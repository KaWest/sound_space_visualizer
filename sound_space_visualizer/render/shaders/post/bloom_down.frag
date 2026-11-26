#version 330
// Dual-filter (Kawase) downsample.
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_src;
uniform vec2 u_texel;  // texel size of the source level
void main() {
    vec2 o = u_texel;
    vec3 c = texture(u_src, v_uv).rgb * 4.0;
    c += texture(u_src, v_uv + vec2(-o.x, -o.y)).rgb;
    c += texture(u_src, v_uv + vec2( o.x, -o.y)).rgb;
    c += texture(u_src, v_uv + vec2(-o.x,  o.y)).rgb;
    c += texture(u_src, v_uv + vec2( o.x,  o.y)).rgb;
    f_color = vec4(c / 8.0, 1.0);
}
