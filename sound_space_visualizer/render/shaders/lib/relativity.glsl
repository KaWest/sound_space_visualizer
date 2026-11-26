// Special-relativistic effects for an observer moving along view-space -Z at speed beta (v/c).
// Directions are unit vectors in view space.

// Rest-frame direction -> observed direction (stars crowd towards the direction of travel).
vec3 aberrate(vec3 dir, float beta) {
    if (beta <= 0.0) return dir;
    float c = -dir.z;                       // cos(angle to forward)
    float c2 = (c + beta) / (1.0 + beta * c);
    vec2 perp = dir.xy;
    float pl = length(perp);
    if (pl < 1e-6) return dir;
    float s2 = sqrt(max(1.0 - c2 * c2, 0.0));
    return vec3(perp / pl * s2, -c2);
}

// Observed direction -> rest-frame direction (inverse of aberrate, for per-pixel sky lookups).
vec3 unaberrate(vec3 dir, float beta) {
    if (beta <= 0.0) return dir;
    float c2 = -dir.z;
    float c = (c2 - beta) / (1.0 - beta * c2);
    vec2 perp = dir.xy;
    float pl = length(perp);
    if (pl < 1e-6) return dir;
    float s = sqrt(max(1.0 - c * c, 0.0));
    return vec3(perp / pl * s, -c);
}

// Doppler factor for light arriving from rest-frame direction `dir` (>1 ahead = blueshift).
float doppler(vec3 dir, float beta) {
    if (beta <= 0.0) return 1.0;
    float gamma = inversesqrt(1.0 - beta * beta);
    return gamma * (1.0 + beta * (-dir.z));
}
