#version 330
#include "lib/common.glsl"
#include "lib/noise.glsl"
// Aurora borealis over mountains and a lake.
//
// Curtains are thin vertical luminous sheets hanging in an altitude band. Each
// sheet follows a wiggly curve z = zc(x) in the horizontal plane. Instead of
// ray-marching a volume (which aliases badly on thin sheets), every view ray is
// intersected with each sheet: scan for sign changes of z(t) - zc(x(t)) and
// refine by bisection. Each crossing adds emission, so folded curtains that the
// ray passes through several times light up correctly. Seen edge-on, the light
// path through a sheet is long, which gives the bright folds real aurora has.

in vec2 v_uv;
out vec4 f_color;

uniform float u_pitch;
uniform float u_tan_half_fov;
uniform float u_glow;            // overall emission (intensity x bass)
uniform float u_coverage;        // 0..1, how much of each curtain is lit
uniform float u_phase;           // curtain motion (integrated speed)
uniform float u_fold;
uniform float u_h0;
uniform float u_h1;
uniform float u_shimmer;         // ray striation contrast (treble)
uniform float u_shimmer_phase;
uniform float u_star_brightness;
uniform float u_lake;
uniform float u_drift;           // palette drift (centroid)
uniform vec3 u_col_low;
uniform vec3 u_col_mid;
uniform vec3 u_col_high;
uniform vec3 u_surge[3];         // x position, amplitude, width

const vec3 CAM = vec3(0.0, 1.5, 0.0);
const int RIBBONS = 4;
const int SCAN = 12;
const int BISECT = 4;

float n1(float x, float seed) { return vnoise(vec2(x, seed * 17.13)); }

// Each ribbon lives in its own rotated frame: u runs along the curtain, w across it.
float ribbon_w(int i) {
    return i == 0 ? -32.0 : (i == 1 ? -60.0 : (i == 2 ? -105.0 : -170.0));
}
float ribbon_angle(int i) {
    return i == 0 ? 0.38 : (i == 1 ? -0.22 : (i == 2 ? 0.14 : -0.3));
}
float fold_amp(int i) { return u_fold * 16.0 * (1.0 + 0.45 * float(i)) + 0.5; }
// Arcs: the curtain recedes towards its ends, so it dips to the horizon at the sides
float arc_k(int i) { return 0.28 / abs(ribbon_w(i)); }

float curve_w(float u, int i) {
    float fi = float(i);
    float w = 0.5 * n1(u * 0.02 + u_phase * 0.35 + fi * 7.3, fi + 1.0)
            + 0.25 * n1(u * 0.047 - u_phase * 0.22 + fi * 2.9, fi + 2.0);
    w = (w / 0.75 - 0.5) * 2.0;                              // -1..1
    float s = sin(u * 0.045 + u_phase * 0.5 + fi * 2.0);
    return ribbon_w(i) - arc_k(i) * u * u + u_fold * (w * 12.0 + s * 4.0) * (1.0 + 0.45 * fi);
}

vec3 palette(float hn) {
    vec3 low = mix(u_col_low, u_col_mid, u_drift * 0.35);
    vec3 c = mix(low, u_col_mid, smoothstep(0.15, 0.5, hn));
    return mix(c, u_col_high, smoothstep(0.45, 0.85, hn));
}

vec3 curtain_emission(vec3 p, vec3 rd, float t, float x, int i) {
    float fi = float(i);
    float hn = (p.y - u_h0) / (u_h1 - u_h0);

    // Which stretches of the curtain are lit
    float cov_n = 0.6 * n1(x * 0.011 + u_phase * 0.08 + fi * 5.0, fi + 7.0)
                + 0.4 * n1(x * 0.027 - u_phase * 0.05, fi + 9.0);
    float cov = smoothstep(1.0 - u_coverage, 1.0 - u_coverage + 0.22, cov_n);
    cov *= cov;   // gaps between lit stretches go properly dark
    if (cov < 1e-3) return vec3(0.0);

    // Ragged lower border; vertical rays (striations) that stretch light upwards
    float h_low = 0.03 + 0.2 * n1(x * 0.025 + u_phase * 0.2, fi + 11.0);
    float rays = n1(x * 0.9 + u_shimmer_phase + fi * 13.0, fi + 3.0);
    rays *= 0.4 + 0.6 * n1(x * 3.3 - u_shimmer_phase * 1.4, fi + 5.0);
    rays = pow(rays, 1.4);
    float r = mix(0.6, rays * 1.6, 0.35 + 0.65 * u_shimmer);
    // Bright stretches have a crisp lower border; dim ones fade in softly
    float profile = smoothstep(h_low, h_low + mix(0.2, 0.03, cov), hn)
                  * exp(-(hn - h_low) * mix(5.0, 1.9, clamp(rays, 0.0, 1.0)))
                  * (1.0 - smoothstep(0.82, 1.0, hn));
    if (profile < 1e-3) return vec3(0.0);

    // Long light path where the sheet is seen edge-on
    float slope = curve_w(x + 0.5, i) - curve_w(x - 0.5, i);
    float ca = cos(ribbon_angle(i)), sa = sin(ribbon_angle(i));
    vec2 nuw = normalize(vec2(-slope, 1.0));
    vec3 n = vec3(nuw.x * ca - nuw.y * sa, 0.0, nuw.x * sa + nuw.y * ca);
    float edge = clamp(0.35 / max(abs(dot(rd, n)), 0.1), 0.35, 3.5);

    float surge = 0.0;
    for (int k = 0; k < 3; k++) {
        float d = (x - u_surge[k].x) / max(u_surge[k].z, 1.0);
        surge += u_surge[k].y * exp(-d * d);
    }

    float fade = exp(-t / 380.0);
    return palette(hn) * profile * cov * r * edge * fade * (1.0 + 2.5 * surge);
}

vec3 aurora(vec3 rd) {
    vec3 acc = vec3(0.0);
    if (rd.y <= 0.0) return acc;
    for (int i = 0; i < RIBBONS; i++) {
        float ca = cos(ribbon_angle(i)), sa = sin(ribbon_angle(i));
        float rdu = rd.x * ca + rd.z * sa;
        float rdw = -rd.x * sa + rd.z * ca;
        if (rdw > -0.02) continue;
        float amp = fold_amp(i);
        float wf = ribbon_w(i);
        float far_bend = arc_k(i) * pow(1.6 * abs(wf), 2.0);
        float t0 = (wf + amp) / rdw;               // nearest possible crossing
        float t1 = (wf - amp - far_bend) / rdw;    // farthest
        // Reject when the ray is outside the altitude band over this whole range
        if (CAM.y + rd.y * t1 < u_h0 || CAM.y + rd.y * t0 > u_h1) continue;
        t1 = min(t1, (u_h1 - CAM.y) / rd.y);
        t0 = max(t0, (u_h0 - CAM.y) / rd.y);
        if (t1 <= t0) continue;
        float dt = (t1 - t0) / float(SCAN);
        float ta = t0;
        float fa = rdw * ta - curve_w(rdu * ta, i);
        for (int s = 1; s <= SCAN; s++) {
            float tb = t0 + dt * float(s);
            float fb = rdw * tb - curve_w(rdu * tb, i);
            if (fa * fb < 0.0) {
                float lo = ta, hi = tb, flo = fa;
                for (int b = 0; b < BISECT; b++) {
                    float tm = 0.5 * (lo + hi);
                    float fm = rdw * tm - curve_w(rdu * tm, i);
                    if (flo * fm <= 0.0) { hi = tm; } else { lo = tm; flo = fm; }
                }
                float th = 0.5 * (lo + hi);
                vec3 ph = CAM + rd * th;
                acc += curtain_emission(ph, rd, th, rdu * th, i);
            }
            ta = tb;
            fa = fb;
        }
    }
    return acc * u_glow;
}

// Mountain ridge (tan of elevation, by azimuth)
float rock_height(float az) {
    float m = 0.5 * n1(az * 4.5 + 3.0, 1.0) + 0.25 * n1(az * 9.7, 2.0) + 0.125 * n1(az * 21.0, 3.0)
            + 0.0625 * n1(az * 47.0, 8.0);
    return 0.01 + 0.16 * pow(m / 0.94, 2.4);
}

// Spruce treeline along the shore: jagged triangles, present in stretches
float tree_height(float az) {
    float tri = 1.0 - abs(fract(az * 140.0 + n1(az * 35.0, 6.0) * 3.0) * 2.0 - 1.0);
    return 0.004 + 0.016 * tri * smoothstep(0.35, 0.55, n1(az * 18.0, 9.0)) * (0.6 + 0.4 * n1(az * 300.0, 4.0));
}

// Mountains faintly lit by the aurora and the night sky, with snow on the peaks.
vec3 mountain_color(float az, float elev, float rock, float trees) {
    vec3 aurora_light = (u_col_low * 0.6 + u_col_mid * 0.4) * u_glow;
    if (elev < trees) {
        return vec3(0.0012, 0.0016, 0.0022) + aurora_light * 0.0012;   // trees stay dark
    }
    float height01 = clamp(elev / max(rock, 1e-3), 0.0, 1.0);          // 0 at the base, 1 on the ridge
    // Which way the slope faces: near the crest it follows the ridgeline; lower
    // down, spurs and gullies (2D noise) take over, so light doesn't form bands.
    float slope = (rock_height(az + 0.006) - rock_height(az - 0.006)) / 0.012;
    float ridge_facing = clamp(0.5 - slope * 1.2, 0.0, 1.0);
    float spurs = n1(az * 55.0 + elev * 140.0, 41.0) * 0.65 + n1(az * 160.0 - elev * 300.0, 43.0) * 0.35;
    float facing = mix(spurs, ridge_facing, smoothstep(0.55, 0.95, height01));
    // Rock texture: streaky strata and scree
    float tex = 0.6 + 0.4 * n1(az * 90.0 + elev * 40.0, 31.0) * n1(elev * 160.0 + az * 20.0, 33.0) * 2.0;

    // Snow cap above a ragged snowline, streaming down gullies
    float snowline = 0.058 + 0.014 * (n1(az * 30.0, 21.0) - 0.5);
    float gully = 0.6 * n1(az * 220.0, 23.0) + 0.4 * n1(az * 70.0 + elev * 25.0, 25.0);
    float snow = smoothstep(snowline - 0.003, snowline + 0.002, elev + (gully - 0.5) * 0.02);
    snow = max(snow, smoothstep(0.012, 0.0, rock - elev) * step(snowline - 0.01, rock) * 0.8);  // ridge crest

    vec3 rock_col = vec3(0.007, 0.008, 0.011) * tex * (0.45 + 0.9 * facing) * (0.55 + 0.45 * height01)
                  + aurora_light * 0.004 * (0.4 + facing);
    vec3 snow_col = vec3(0.040, 0.045, 0.056) * (0.5 + 0.7 * facing)
                  + aurora_light * 0.028 * (0.5 + 0.7 * facing);
    return mix(rock_col, snow_col, snow);
}

vec3 stars(vec3 rd) {
    const float S = 420.0;
    vec3 cell = floor(rd * S);
    float h = hash13(cell);
    if (h < 0.992) return vec3(0.0);
    vec3 c = normalize((cell + hash33(cell)) / S);
    float d = length(rd - c) * S;
    float mag = pow(hash13(cell + 3.7), 3.0);
    float tw = 0.75 + 0.25 * sin(u_time * (2.0 + 6.0 * h) + h * 400.0);
    vec3 col = mix(vec3(1.0, 0.85, 0.7), vec3(0.75, 0.85, 1.0), hash13(cell + 9.1));
    return col * exp(-d * d / 0.12) * (0.15 + 2.0 * mag) * tw;
}

// Everything visible along a direction from the camera (above the water line).
vec3 world(vec3 rd) {
    float elev = rd.y / length(rd.xz);           // tan(elevation)
    float az = atan(rd.x, -rd.z);
    vec3 sky = mix(vec3(0.010, 0.014, 0.028), vec3(0.0015, 0.002, 0.006), smoothstep(0.0, 0.7, elev));
    sky += vec3(0.002, 0.008, 0.004) * exp(-elev * 18.0);   // faint green airglow at the horizon
    float rock = rock_height(az);
    float trees = tree_height(az);
    if (elev < max(rock, trees)) return mountain_color(az, elev, rock, trees);
    return sky + stars(rd) * u_star_brightness + aurora(rd);
}

void main() {
    vec2 p = (v_uv * 2.0 - 1.0) * vec2(u_resolution.x / u_resolution.y, 1.0) * u_tan_half_fov;
    float cp = cos(u_pitch), sp = sin(u_pitch);
    // Camera looks along -Z, pitched up: right = +X, up = (0, cp, sp), forward = (0, sp, -cp)
    vec3 rd = normalize(vec3(p.x, cp * p.y + sp, sp * p.y - cp));

    vec3 col;
    if (rd.y >= 0.0) {
        col = world(rd);
    } else if (u_lake > 0.5) {
        // Lake: mirror the sky, with ripples that calm with distance
        float t = CAM.y / -rd.y;
        vec3 hit = CAM + rd * t;
        float ripple = (vnoise(hit.xz * vec2(0.35, 1.2) + vec2(0.0, u_time * 0.25)) - 0.5);
        ripple += 0.5 * (vnoise(hit.xz * vec2(0.9, 2.6) - vec2(u_time * 0.2, 0.0)) - 0.5);
        float calm = 1.0 / (1.0 + t * 0.08);
        vec3 rr = normalize(vec3(rd.x + ripple * 0.006 * calm, max(-rd.y + ripple * 0.004 * calm, 0.001), rd.z));
        float fresnel = 0.02 + 0.98 * pow(1.0 - abs(rd.y), 5.0);
        col = world(rr) * mix(0.35, 0.85, fresnel) * vec3(0.85, 0.92, 1.0);
    } else {
        // Snowy ground, faintly lit by the aurora
        col = vec3(0.004, 0.005, 0.008) + u_col_low * u_glow * 0.004;
    }
    f_color = vec4(col, 1.0);
}
