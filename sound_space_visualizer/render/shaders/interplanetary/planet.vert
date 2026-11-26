#version 330
// Camera-facing billboard that conservatively covers a sphere (plus rings and
// atmosphere) of bounding radius u_extent. The fragment shader ray-traces it.
in vec2 in_corner;
uniform mat4 u_proj;
uniform vec3 u_center;    // view space
uniform float u_extent;
out vec3 v_view;

void main() {
    float d = length(u_center);
    if (d < u_extent * 2.5) {
        // Too close for a billboard: cover the whole screen and rebuild view rays
        gl_Position = vec4(in_corner, 0.0, 1.0);
        v_view = vec3(in_corner.x / u_proj[0][0], in_corner.y / u_proj[1][1], -1.0);
        return;
    }
    vec3 fwd = u_center / d;
    vec3 ref = abs(fwd.y) < 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 right = normalize(cross(fwd, ref));
    vec3 up = cross(right, fwd);
    // Radius of the tangent cone at the centre's distance
    float s = u_extent * d / sqrt(d * d - u_extent * u_extent);
    vec3 p = u_center + (right * in_corner.x + up * in_corner.y) * s;
    v_view = p;
    gl_Position = u_proj * vec4(p, 1.0);
}
