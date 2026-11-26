#version 330
#include "lib/common.glsl"
#include "lib/noise.glsl"
// Ray-traced planet: exact sphere, procedural surface (rocky, gas giant, ice,
// lava), atmosphere rim and halo, optional rings shadowed by the planet.
// Output is premultiplied alpha; depth is written from the actual hit point.

in vec3 v_view;
out vec4 f_color;

uniform mat4 u_proj;
uniform vec3 u_center;
uniform float u_radius;
uniform int u_kind;           // 0 rocky, 1 gas giant, 2 ice, 3 lava
uniform vec3 u_col_a;
uniform vec3 u_col_b;
uniform vec3 u_atmo;
uniform float u_atmo_strength;
uniform float u_ring;         // 0 = none
uniform vec3 u_axis;          // spin axis / ring normal, view space
uniform float u_spin;
uniform float u_seed;
uniform vec3 u_sun;           // direction towards the sun, view space
uniform float u_sun_intensity;

const float FAR_DEPTH = 0.999999;

float depth_of(vec3 p) {
    vec4 c = u_proj * vec4(p, 1.0);
    return clamp((c.z / c.w) * 0.5 + 0.5, 0.0, FAR_DEPTH);
}

// Local frame: y = spin axis. Columns t, axis, b.
mat3 planet_frame() {
    vec3 a = normalize(u_axis);
    vec3 ref = abs(a.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 t = normalize(cross(a, ref));
    return mat3(t, a, cross(a, t));
}

float worley(vec3 p) {
    vec3 i = floor(p), f = fract(p);
    float d = 8.0;
    for (int z = -1; z <= 1; z++)
    for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++) {
        vec3 g = vec3(x, y, z);
        vec3 o = hash33(i + g + u_seed * 13.0);
        d = min(d, length(g + o - f));
    }
    return d;
}

vec3 surface(vec3 q, out vec3 emit) {
    emit = vec3(0.0);
    vec3 s = q + u_seed * 7.1;
    if (u_kind == 0) {                                   // rocky, cratered
        float h = fbm(s * 3.0, 5);
        vec3 col = mix(u_col_b, u_col_a, smoothstep(0.3, 0.7, h));
        float d = worley(q * 5.0);
        col *= 1.0 - 0.45 * smoothstep(0.34, 0.12, d);   // crater bowl
        col += u_col_a * 0.35 * smoothstep(0.06, 0.0, abs(d - 0.36));  // bright rim
        float d2 = worley(q * 13.0 + 4.0);
        col *= 1.0 - 0.25 * smoothstep(0.3, 0.1, d2);
        return col;
    }
    if (u_kind == 1) {                                   // gas giant: bands + storm
        float warp = fbm(s * vec3(2.5, 9.0, 2.5), 4);
        float bands = sin(q.y * 16.0 + warp * 5.0 + u_seed * 3.0);
        vec3 col = mix(u_col_a, u_col_b, 0.5 + 0.5 * bands);
        col *= 0.85 + 0.3 * fbm(s * vec3(5.0, 28.0, 5.0), 3);
        vec3 sc = normalize(vec3(cos(u_seed * 5.0), -0.35, sin(u_seed * 5.0)));
        vec3 dq = (q - sc) * vec3(1.0, 2.4, 1.0);
        float storm = smoothstep(0.22, 0.06, length(dq));
        float swirl = sin(length(dq) * 60.0 - atan(dq.z, dq.x) * 2.0);
        col = mix(col, u_col_b * 1.25 + vec3(0.12, 0.03, 0.0) + 0.05 * swirl, storm);
        return col;
    }
    if (u_kind == 2) {                                   // ice, with dark cracks
        float h = fbm(s * 4.0, 5);
        vec3 col = mix(u_col_a, u_col_b, h * 0.6);
        float cracks = 1.0 - smoothstep(0.0, 0.025, abs(fbm(s * 6.0 + 3.0, 4) - 0.5));
        return mix(col, u_col_b * 0.5, cracks * 0.75);
    }
    // lava: dark crust, glowing cracks
    float h = fbm(s * 3.5, 5);
    vec3 col = u_col_a * (0.5 + h);
    float crack = 1.0 - smoothstep(0.0, 0.05, abs(fbm(s * 5.0, 5) - 0.5));
    float pulse = 0.75 + 0.25 * sin(u_time * 1.3 + h * 20.0);
    emit = u_col_b * crack * 2.6 * pulse;
    return col * (1.0 - crack);
}

void main() {
    vec3 rd = normalize(v_view);
    vec3 c = u_center;
    float R = u_radius;
    vec3 L = normalize(u_sun);

    // Sphere
    float tca = dot(c, rd);
    float d2 = dot(c, c) - tca * tca;
    float t_s = 1e9;
    if (d2 < R * R && tca > 0.0) t_s = tca - sqrt(R * R - d2);

    // Atmosphere halo just outside the limb
    vec3 halo = vec3(0.0);
    float dmin = sqrt(max(d2, 0.0));
    if (u_atmo_strength > 0.0 && dmin > R && tca > 0.0) {
        float h = (dmin - R) / (R * 0.07);
        vec3 nrm = normalize(rd * tca - c);
        float lit = smoothstep(-0.35, 0.5, dot(nrm, L));
        halo = u_atmo * exp(-h * 2.2) * lit * u_atmo_strength * 1.6 * u_sun_intensity;
    }

    // Rings
    float t_r = -1.0;
    float ring_a = 0.0;
    vec3 ring_col = vec3(0.0);
    if (u_ring > 0.5) {
        vec3 n = normalize(u_axis);
        float denom = dot(rd, n);
        if (abs(denom) > 1e-4) {
            float t = dot(c, n) / denom;
            if (t > 0.0) {
                vec3 pr = rd * t;
                float r = length(pr - c) / R;
                if (r > 1.3 && r < 2.35) {
                    float dens = 0.55 * vnoise(vec2(r * 14.0, u_seed * 5.0))
                               + 0.3 * vnoise(vec2(r * 40.0, u_seed * 9.0))
                               + 0.15 * vnoise(vec2(r * 120.0, u_seed * 3.0));
                    dens = 0.15 + 0.85 * smoothstep(0.2, 0.8, dens);
                    dens *= smoothstep(1.3, 1.38, r) * smoothstep(2.35, 2.2, r);
                    dens *= 1.0 - 0.85 * smoothstep(0.02, 0.0, abs(r - 1.78));   // a gap
                    // Planet's shadow on the rings
                    vec3 oc = pr - c;
                    float b = dot(oc, L);
                    float disc = b * b - (dot(oc, oc) - R * R);
                    float shadow = (disc > 0.0 && -b - sqrt(disc) > 0.0) ? 1.0 : 0.0;
                    float lit = (1.0 - 0.92 * shadow) * (0.35 + 0.65 * abs(dot(n, L)));
                    ring_col = mix(u_col_a, vec3(0.75, 0.68, 0.58), 0.5) * 0.8 * lit * u_sun_intensity;
                    ring_a = dens * 0.75;
                    t_r = t;
                }
            }
        }
    }

    vec3 col = vec3(0.0);
    float alpha = 0.0;
    float depth = FAR_DEPTH;

    if (t_s < 1e8) {
        vec3 p = rd * t_s;
        vec3 n = normalize(p - c);
        mat3 F = planet_frame();
        vec3 q = transpose(F) * n;
        float cs = cos(u_spin), sn = sin(u_spin);
        q = vec3(cs * q.x + sn * q.z, q.y, -sn * q.x + cs * q.z);
        vec3 emit;
        vec3 albedo = surface(q, emit);
        float ndl = dot(n, L);
        float light = mix(max(ndl, 0.0), smoothstep(-0.12, 0.3, ndl), 0.3);
        col = albedo * (light * u_sun_intensity + 0.012) + emit;
        // Atmospheric rim on the lit side
        float rim = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);
        col += u_atmo * rim * u_atmo_strength * smoothstep(-0.25, 0.5, ndl) * 1.5 * u_sun_intensity;
        alpha = 1.0;
        depth = depth_of(p);
    } else {
        col = halo;
    }

    if (t_r > 0.0 && ring_a > 0.0 && t_r < t_s) {
        col = ring_col * ring_a + col * (1.0 - ring_a);
        alpha = ring_a + alpha * (1.0 - ring_a);
        if (ring_a > 0.4) depth = min(depth, depth_of(rd * t_r));
    }

    if (alpha <= 0.0 && dot(col, col) < 1e-8) discard;
    gl_FragDepth = depth;
    f_color = vec4(col, alpha);
}
