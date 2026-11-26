#version 330
#include "lib/common.glsl"
#include "lib/noise.glsl"
// Schwarzschild black hole with a thin accretion disk, in units where the
// Schwarzschild radius r_s = 1 (photon sphere 1.5, innermost stable orbit 3).
//
// Each pixel's light ray is traced backwards from the camera. Null geodesics
// are integrated with the standard Binet-equation form
//     d2x/dt2 = -1.5 * r_s * h^2 * x / r^5,   h = |x cross v|
// which bends light correctly: Einstein ring, photon ring, and the far side of
// the disk lifted over and under the shadow.

in vec2 v_uv;
out vec4 f_color;

uniform vec3 u_cam_pos;
uniform mat3 u_cam_rot;          // camera -> world
uniform float u_tan_half_fov;
uniform int u_steps;
uniform float u_rs;              // Schwarzschild radius (1.0, breathes with bass)
uniform float u_disk_in;
uniform float u_disk_out;
uniform float u_disk_temp;       // base temperature (K)
uniform float u_disk_gain;       // emission (pulse)
uniform float u_doppler;         // 0 = film look, 1 = physical beaming/redshift
uniform float u_warm;            // 0..1 blend towards a warm "film" palette
uniform float u_flow_time;       // disk rotation clock (turbulence speed)
uniform float u_ring_gain;       // photon ring glow (bass)
uniform float u_twinkle;         // lensed star twinkle (treble)
uniform vec3 u_waves[3];         // spiral density waves: radius, amplitude, width

vec3 stars(vec3 rd) {
    vec3 col = vec3(0.0);
    // Two cell sizes: many faint stars, fewer bright ones
    for (int layer = 0; layer < 2; layer++) {
        float S = layer == 0 ? 260.0 : 90.0;
        vec3 cell = floor(rd * S);
        float h = hash13(cell + float(layer) * 31.0);
        float thresh = layer == 0 ? 0.985 : 0.996;
        if (h > thresh) {
            vec3 c = normalize((cell + hash33(cell)) / S);
            float d = length(rd - c) * S;
            float mag = pow(hash13(cell + 5.3), 4.0) * (layer == 0 ? 1.0 : 2.5);
            float tw = 1.0 + u_twinkle * 0.6 * sin(u_time * (4.0 + 9.0 * h) + h * 300.0);
            vec3 tint = mix(vec3(1.0, 0.8, 0.6), vec3(0.7, 0.8, 1.0), hash13(cell + 8.0));
            col += tint * exp(-d * d / (layer == 0 ? 0.08 : 0.03)) * (0.2 + 2.0 * mag) * tw;
        }
    }
    // Faint galactic band and dust
    float band = exp(-pow(dot(rd, normalize(vec3(0.2, 0.9, 0.4))), 2.0) / 0.02);
    col += vec3(0.5, 0.45, 0.4) * band * fbm(rd * 7.0, 5) * 0.05;
    return col;
}

// Disk emission at a crossing point. Returns colour; alpha via `a`.
vec3 disk(vec3 p, vec3 ray_dir, out float a) {
    float r = length(p.xz);
    a = 0.0;
    if (r < u_disk_in || r > u_disk_out) return vec3(0.0);
    float phi = atan(p.z, p.x);

    // Differential (Keplerian) rotation winds the turbulence into spirals.
    // Two phases cross-fade so the winding never grows without bound.
    float omega = 0.9 * pow(r, -1.5);
    const float P = 24.0;
    float ta = mod(u_flow_time, P), tb = mod(u_flow_time + 0.5 * P, P);
    float wa = abs(1.0 - 2.0 * ta / P);
    float turb = 0.0;
    for (int k = 0; k < 2; k++) {
        float tt = k == 0 ? ta : tb;
        float ph = phi + omega * tt * 6.0;
        vec3 q = vec3(cos(ph) * 3.0, sin(ph) * 3.0, log(r) * 7.0);
        float n = fbm(q + float(k) * 17.0, 5);
        turb += (k == 0 ? (1.0 - wa) : wa) * n;
    }
    float streaks = fbm(vec3(cos(phi) * 9.0, sin(phi) * 9.0, r * 1.7 - u_flow_time * 0.3), 3);

    // Thin-disk temperature profile (peaks just outside the inner edge)
    float x = u_disk_in / r;
    float T = u_disk_temp * pow(x, 0.75) * pow(max(1.0 - sqrt(x * 0.92), 0.0), 0.25) * 1.9;

    // Spiral density waves sent out by onsets
    float wave = 0.0;
    for (int i = 0; i < 3; i++) {
        if (u_waves[i].y <= 0.0) continue;
        float spiral = u_waves[i].x + phi / TAU * 1.6;
        float d = (r - spiral) / u_waves[i].z;
        float d2 = (r - spiral - 1.6) / u_waves[i].z;   // next winding
        wave += u_waves[i].y * (exp(-d * d) + exp(-d2 * d2));
    }

    // Relativistic shift: orbital Doppler + gravitational redshift
    vec3 v_dir = normalize(vec3(-p.z, 0.0, p.x));
    float beta = clamp(sqrt(0.5 / r), 0.0, 0.7);
    float gamma = inversesqrt(1.0 - beta * beta);
    float cos_t = dot(v_dir, -ray_dir);
    float g = 1.0 / (gamma * (1.0 - beta * cos_t)) * sqrt(max(1.0 - 1.0 / r, 0.02));
    g = mix(1.0, g, u_doppler);

    float T_obs = T * g;
    vec3 bb = blackbody(T_obs);
    bb /= max(max(bb.r, bb.g), max(bb.b, 1e-3));
    vec3 warm = mix(vec3(1.0, 0.30, 0.05), vec3(1.0, 0.66, 0.30), smoothstep(0.35, 1.1, T / u_disk_temp));
    vec3 col = mix(bb, warm, u_warm);

    float density = smoothstep(u_disk_in, u_disk_in + 0.25, r) * smoothstep(u_disk_out, u_disk_out * 0.6, r);
    density *= 0.35 + 1.1 * turb * turb + 0.3 * streaks;
    float brightness = pow(T / u_disk_temp, 3.0) * pow(g, 3.0) * u_disk_gain * (1.0 + 2.5 * wave);
    a = clamp(density * 1.6, 0.0, 1.0);
    return col * brightness * density * 3.0;
}

void main() {
    vec2 p = (v_uv * 2.0 - 1.0) * vec2(u_resolution.x / u_resolution.y, 1.0) * u_tan_half_fov;
    vec3 rd = u_cam_rot * normalize(vec3(p, -1.0));

    vec3 pos = u_cam_pos;
    vec3 vel = rd;
    float h2 = dot(cross(pos, vel), cross(pos, vel));
    float escape_r = max(length(u_cam_pos) * 1.3, 40.0);

    vec3 col = vec3(0.0);
    float trans = 1.0;            // remaining transparency along the ray
    bool captured = false;

    for (int i = 0; i < u_steps; i++) {
        float r2 = dot(pos, pos);
        float r = sqrt(r2);
        if (r < u_rs) { captured = true; break; }
        if (r > escape_r && dot(pos, vel) > 0.0) break;

        float dt = clamp(0.035 * r2, 0.03, 2.5);
        vec3 acc = -1.5 * u_rs * h2 * pos / (r2 * r2 * r);
        vec3 prev = pos;
        vel += acc * dt;
        pos += vel * dt;

        // Crossed the disk plane?
        if (prev.y * pos.y < 0.0) {
            float t = prev.y / (prev.y - pos.y);
            vec3 hit = mix(prev, pos, t);
            float a;
            vec3 e = disk(hit, normalize(vel), a);
            col += trans * e;
            trans *= 1.0 - a * 0.85;
            if (trans < 0.02) break;
        }
    }

    float trans_ring = trans;
    if (!captured) col += trans * stars(normalize(vel));

    // Photon ring: rays aimed just outside the critical impact parameter
    // b_c = (3*sqrt(3)/2) r_s orbit the hole before escaping. Computed from the
    // conserved h (= b) rather than the sampled path, so it stays smooth.
    float b = sqrt(h2) / u_rs;
    float ring = exp(-pow((b - 2.598) / 0.06, 2.0)) * step(2.56, b);
    col += vec3(1.0, 0.72, 0.42) * ring * u_ring_gain * trans_ring;

    f_color = vec4(col, 1.0);
}
