#version 330
// Dual-filter (Kawase) upsample; result is added onto the larger level.
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_src;
uniform vec2 u_texel;  // texel size of the source (smaller) level
void main() {
    vec2 o = u_texel;
    vec3 c = texture(u_src, v_uv + vec2(-2.0 * o.x, 0.0)).rgb;
    c += texture(u_src, v_uv + vec2( 2.0 * o.x, 0.0)).rgb;
    c += texture(u_src, v_uv + vec2(0.0, -2.0 * o.y)).rgb;
    c += texture(u_src, v_uv + vec2(0.0,  2.0 * o.y)).rgb;
    c += texture(u_src, v_uv + vec2(-o.x, -o.y)).rgb * 2.0;
    c += texture(u_src, v_uv + vec2( o.x, -o.y)).rgb * 2.0;
    c += texture(u_src, v_uv + vec2(-o.x,  o.y)).rgb * 2.0;
    c += texture(u_src, v_uv + vec2( o.x,  o.y)).rgb * 2.0;
    f_color = vec4(c / 12.0, 1.0);
}
