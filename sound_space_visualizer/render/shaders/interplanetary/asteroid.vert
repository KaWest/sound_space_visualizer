#version 330
// Instanced low-poly asteroid. Rotation is computed here from a per-instance
// axis, spin rate and seed, so the CPU only moves positions.
in vec3 in_position;
in vec3 in_normal;
in vec3 i_pos;
in float i_scale;
in vec3 i_axis;
in float i_spin;
in float i_seed;

uniform mat4 u_proj;
uniform mat4 u_view;
uniform float u_time;

out vec3 v_normal;
out vec3 v_view;
out vec3 v_obj;
out float v_seed;

vec3 rotate(vec3 v, vec3 k, float a) {
    float c = cos(a), s = sin(a);
    return v * c + cross(k, v) * s + k * dot(k, v) * (1.0 - c);
}

void main() {
    float a = u_time * i_spin + i_seed * 6.2831;
    vec3 p = rotate(in_position, i_axis, a) * i_scale + i_pos;
    vec4 vp = u_view * vec4(p, 1.0);
    v_view = vp.xyz;
    v_normal = mat3(u_view) * rotate(in_normal, i_axis, a);
    v_obj = in_position + i_seed * 10.0;
    v_seed = i_seed;
    gl_Position = u_proj * vp;
}
