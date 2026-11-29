// The mushroom cloud's air: a three-dimensional large-eddy simulation, run on the GPU with CUDA
// (compiled at start-up by NVRTC, driven from src/globe/nuke_sim.rs).
//
// Grid: NX x NY x NZ cubic cells of side h; x, y horizontal (ground zero under the middle), z up
// from the ground. Staggered: scalars at cell centres [(k NY + j) NX + i], u on the x faces
// (NX + 1 in x), v on the y faces (NY + 1 in y), w on the z faces (NZ + 1 in z). The air's
// density falls with height (rho0(z)) and the flow keeps div(rho0 v) = 0 (anelastic): a rising
// parcel expands as the real one does. The grid is coarsened and widened as the cloud grows
// (`regrid`), so the cloud always spans a hundred cells or more and its large eddies are the
// flow's own; what is smaller than a cell mixes by a Smagorinsky eddy diffusivity.
//
// Scalars: th the potential temperature (K, all of it: the atmosphere's stable layering is in
// it), qv water vapour and qc cloud water (kg per kg of air), sm what is left of the fireball
// (1 = undiluted), du dust (kg per m^3).

#define G 9.81f
#define CP 1005.0f
#define LV 2.5e6f
#define RV 461.5f

#define IDX int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y, k = blockIdx.z * blockDim.z + threadIdx.z

__device__ inline float samp(const float* f, int nx, int ny, int nz, float x, float y, float z) {
    x = fminf(fmaxf(x, 0.0f), (float)(nx - 1));
    y = fminf(fmaxf(y, 0.0f), (float)(ny - 1));
    z = fminf(fmaxf(z, 0.0f), (float)(nz - 1));
    int i = min((int)x, nx - 2), j = min((int)y, ny - 2), k = min((int)z, nz - 2);
    float fx = x - (float)i, fy = y - (float)j, fz = z - (float)k;
    size_t sx = 1, sy = (size_t)nx, sz = (size_t)nx * ny;
    const float* p = f + (size_t)k * sz + (size_t)j * sy + i;
    float a = (p[0] * (1.0f - fx) + p[sx] * fx) * (1.0f - fy) + (p[sy] * (1.0f - fx) + p[sy + sx] * fx) * fy;
    float b = (p[sz] * (1.0f - fx) + p[sz + sx] * fx) * (1.0f - fy) + (p[sz + sy] * (1.0f - fx) + p[sz + sy + sx] * fx) * fy;
    return a * (1.0f - fz) + b * fz;
}

// The air's velocity (m/s) at a point (grid units).
__device__ inline void vel(const float* u, const float* v, const float* w, int NX, int NY, int NZ, float X, float Y, float Z, float* o) {
    o[0] = samp(u, NX + 1, NY, NZ, X, Y - 0.5f, Z - 0.5f);
    o[1] = samp(v, NX, NY + 1, NZ, X - 0.5f, Y, Z - 0.5f);
    o[2] = samp(w, NX, NY, NZ + 1, X - 0.5f, Y - 0.5f, Z);
}

// Where the air now at (X, Y, Z) was a time step ago (second order).
__device__ inline void depart(const float* u, const float* v, const float* w, int NX, int NY, int NZ, float X, float Y, float Z, float dth, float fall, float* D) {
    float a[3];
    vel(u, v, w, NX, NY, NZ, X, Y, Z, a);
    float Xm = X - 0.5f * dth * a[0], Ym = Y - 0.5f * dth * a[1], Zm = Z - 0.5f * dth * (a[2] - fall);
    vel(u, v, w, NX, NY, NZ, Xm, Ym, Zm, a);
    D[0] = X - dth * a[0];
    D[1] = Y - dth * a[1];
    D[2] = fmaxf(Z - dth * (a[2] - fall), 0.0f);
}

// Semi-Lagrangian step of one field (nx x ny x nz samples at (i + ox, j + oy, k + oz)):
// dst = src carried by the flow over dt (dth = dt / h; negative: backwards). `fall`: the speed
// (m/s) its matter sinks through the air.
extern "C" __global__ void advect(float* dst, const float* src, const float* u, const float* v, const float* w, int NX, int NY, int NZ,
                                  int nx, int ny, int nz, float ox, float oy, float oz, float dth, float fall) {
    IDX;
    if (i >= nx || j >= ny || k >= nz) return;
    float D[3];
    depart(u, v, w, NX, NY, NZ, (float)i + ox, (float)j + oy, (float)k + oz, dth, fall, D);
    dst[((size_t)k * ny + j) * nx + i] = samp(src, nx, ny, nz, D[0] - ox, D[1] - oy, D[2] - oz);
}

// MacCormack correction: fwd = advect(src, dt), bck = advect(fwd, -dt); the error of the two
// steps is taken off, and the result kept within what the air it came from held.
extern "C" __global__ void maccormack(float* dst, const float* src, const float* fwd, const float* bck, const float* u, const float* v, const float* w,
                                      int NX, int NY, int NZ, int nx, int ny, int nz, float ox, float oy, float oz, float dth, float fall) {
    IDX;
    if (i >= nx || j >= ny || k >= nz) return;
    size_t c = ((size_t)k * ny + j) * nx + i;
    float D[3];
    depart(u, v, w, NX, NY, NZ, (float)i + ox, (float)j + oy, (float)k + oz, dth, fall, D);
    float x = D[0] - ox, y = D[1] - oy, z = D[2] - oz;
    if (x < 0.0f || y < 0.0f || z < 0.0f || x > (float)(nx - 1) || y > (float)(ny - 1) || z > (float)(nz - 1)) { dst[c] = fwd[c]; return; }
    int i0 = min((int)x, nx - 2), j0 = min((int)y, ny - 2), k0 = min((int)z, nz - 2);
    float lo = 1e30f, hi = -1e30f;
    for (int n = 0; n < 8; ++n) {
        float s = src[((size_t)(k0 + (n >> 2)) * ny + j0 + ((n >> 1) & 1)) * nx + i0 + (n & 1)];
        lo = fminf(lo, s);
        hi = fmaxf(hi, s);
    }
    dst[c] = fminf(fmaxf(fwd[c] + 0.5f * (src[c] - bck[c]), lo), hi);
}

// Buoyancy on the vertical speed: hot air is light (to the limit of g), moist air a little
// lighter, cloud water and dust are carried weight. The top of the grid absorbs what reaches it.
extern "C" __global__ void forces(float* w, const float* th, const float* qv, const float* qc, const float* du,
                                  const float* th0, const float* qv0, const float* rho0, int NX, int NY, int NZ, float dt, float ks) {
    IDX;
    if (i >= NX || j >= NY || k < 1 || k >= NZ) return;
    size_t sz = (size_t)NX * NY;
    size_t b = ((size_t)k * NY + j) * NX + i, a = b - sz;
    float t = 0.5f * (th[a] + th[b]), t0 = 0.5f * (th0[k - 1] + th0[k]);
    float dq = 0.5f * (qv[a] + qv[b]) - 0.5f * (qv0[k - 1] + qv0[k]);
    float load = 0.5f * (qc[a] + qc[b]) + 0.5f * (du[a] / rho0[k - 1] + du[b] / rho0[k]);
    float wn = w[b] + dt * G * ((t - t0) / t + 0.61f * dq - load);
    // (and the air above `ks` cells, the middle stratosphere: nothing of the cloud belongs there)
    float s = fmaxf(fmaxf(((float)k - 0.9f * (float)NZ) / (0.1f * (float)NZ), ((float)k - ks) / (0.2f * ks)), 0.0f);
    w[b] = wn / (1.0f + dt * 0.5f * s * s);
}

// The ground's drag on the lowest layer of air (a drag coefficient of ~0.02).
extern "C" __global__ void drag(float* u, float* v, int NX, int NY, float dt, float h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i <= NX && j < NY) { size_t c = (size_t)j * (NX + 1) + i; u[c] /= 1.0f + dt * 0.02f * fabsf(u[c]) / h; }
    if (i < NX && j <= NY) { size_t c = (size_t)j * NX + i; v[c] /= 1.0f + dt * 0.02f * fabsf(v[c]) / h; }
}

// Water: vapour condenses where the air is cooled below its dew point and the cloud evaporates
// where it mixes with dry air; the heat it gives or takes goes into the air. The fireball's
// glowing gas loses heat by radiation. `pi0`: the Exner function (T = th * pi0), `p0`: Pa.
extern "C" __global__ void thermo(float* th, float* qv, float* qc, const float* pi0, const float* p0, int NX, int NY, int NZ, float dt) {
    IDX;
    if (i >= NX || j >= NY || k >= NZ) return;
    size_t c = ((size_t)k * NY + j) * NX + i;
    float pi = pi0[k], p = p0[k];
    float T = th[c] * pi;
    if (T > 900.0f) {
        float t2 = T * 1e-3f;
        // (set by how long a fireball stays luminous: ~2900 K at ten times the flash's peak (3 s
        // at 100 kt, as its light then says), orange at ten seconds, a dull red at twenty: nuke.glsl)
        T = fmaxf(T - dt * 2.5f * t2 * t2 * t2 * t2, 900.0f);
        th[c] = T / pi;
    }
    float q = qv[c], l = qc[c];
    if (T < 380.0f) {
        float es = 610.94f * expf(17.625f * (T - 273.15f) / (T - 30.11f));
        float qs = es < 0.5f * p ? 0.622f * es / (p - es) : 1e3f;
        float d = (q - qs) / (1.0f + LV * LV * qs / (CP * RV * T * T));
        if (d < 0.0f) d = -fminf(-d, l);
        q -= d;
        l += d;
        th[c] += LV * d / (CP * pi);
    } else if (l > 0.0f) {
        q += l;
        l = 0.0f;
    }
    qv[c] = q;
    qc[c] = fmaxf(l, 0.0f);
}

// The wind over the ground lifts dust into the lowest cells (the afterwinds that feed the stem).
extern "C" __global__ void surface(float* du, const float* u, const float* v, int NX, int NY, float dt, float h, float thresh, float rate, float cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= NX || j >= NY) return;
    float uc = 0.5f * (u[(size_t)j * (NX + 1) + i] + u[(size_t)j * (NX + 1) + i + 1]);
    float vc = 0.5f * (v[(size_t)j * NX + i] + v[(size_t)(j + 1) * NX + i]);
    float e = fmaxf(sqrtf(uc * uc + vc * vc) - thresh, 0.0f);
    size_t c = (size_t)j * NX + i;
    du[c] = fminf(du[c] + dt * rate * e * e / h, fmaxf(cap, du[c]));
}

// ---- turbulence below the grid: Smagorinsky. K = (Cs h)^2 |S|, none where the air is stably
// layered against the shear (Richardson number above 1/4), more where it is unstable.
extern "C" __global__ void eddy(float* K, const float* u, const float* v, const float* w, const float* th, int NX, int NY, int NZ, float h, float cs, float kmax) {
    IDX;
    if (i >= NX || j >= NY || k >= NZ) return;
    size_t c = ((size_t)k * NY + j) * NX + i;
    float X = (float)i + 0.5f, Y = (float)j + 0.5f, Z = (float)k + 0.5f;
    float a[3], b[3];
    float gr[3][3];
    for (int d = 0; d < 3; ++d) {
        vel(u, v, w, NX, NY, NZ, X + (d == 0 ? 0.5f : 0.0f), Y + (d == 1 ? 0.5f : 0.0f), Z + (d == 2 ? 0.5f : 0.0f), a);
        vel(u, v, w, NX, NY, NZ, X - (d == 0 ? 0.5f : 0.0f), Y - (d == 1 ? 0.5f : 0.0f), Z - (d == 2 ? 0.5f : 0.0f), b);
        for (int m = 0; m < 3; ++m) gr[m][d] = (a[m] - b[m]) / h;
    }
    float S2 = 0.0f;
    for (int m = 0; m < 3; ++m)
        for (int d = 0; d < 3; ++d) {
            float s = 0.5f * (gr[m][d] + gr[d][m]);
            S2 += 2.0f * s * s;
        }
    size_t sz = (size_t)NX * NY;
    int km = max(k - 1, 0), kp = min(k + 1, NZ - 1);
    float N2 = G * (th[c + (size_t)(kp - k) * sz] - th[c - (size_t)(k - km) * sz]) / ((float)max(kp - km, 1) * h * th[c]);
    float stab = sqrtf(fminf(fmaxf(1.0f - 4.0f * N2 / fmaxf(S2, 1e-8f), 0.0f), 9.0f));
    float l = cs * h;
    K[c] = fminf(l * l * sqrtf(S2) * stab, kmax);
}

// One explicit step of the mixing of a field by K (at the cell centres); nothing through the
// edges. dtk = dt / h^2.
extern "C" __global__ void diffuse(float* dst, const float* src, const float* K, int NX, int NY, int NZ, int nx, int ny, int nz, float ox, float oy, float oz, float dtk) {
    IDX;
    if (i >= nx || j >= ny || k >= nz) return;
    size_t sy = (size_t)nx, sz = (size_t)nx * ny;
    size_t c = (size_t)k * sz + (size_t)j * sy + i;
    float f = src[c];
    float kx = (float)i + ox - 0.5f, ky = (float)j + oy - 0.5f, kz = (float)k + oz - 0.5f;
    float kc = samp(K, NX, NY, NZ, kx, ky, kz);
    if (kc <= 0.0f) { dst[c] = f; return; }
    float d = 0.0f;
    if (i < nx - 1) d += src[c + 1] - f;
    if (i > 0) d += src[c - 1] - f;
    if (j < ny - 1) d += src[c + sy] - f;
    if (j > 0) d += src[c - sy] - f;
    if (k < nz - 1) d += src[c + sz] - f;
    if (k > 0) d += src[c - sz] - f;
    dst[c] = f + dtk * kc * d;
}

// ---- the pressure: div(rho0 v) = 0
// Every multigrid level has the same form (cells of side h_l = 2^l h): for cell (i, j, k)
//   sum over neighbours a_n (phi_n - phi_c) = b,   a = rho0[k] sideways, rhof[k + 1] up, rhof[k] down
// with the ground closed and the sides and the top open (phi = 0 on the face). b = h^2 div(rho0 v).

extern "C" __global__ void divergence(float* b, const float* u, const float* v, const float* w, const float* rho0, const float* rhof, int NX, int NY, int NZ, float h) {
    IDX;
    if (i >= NX || j >= NY || k >= NZ) return;
    size_t c = ((size_t)k * NY + j) * NX + i;
    float du = u[((size_t)k * NY + j) * (NX + 1) + i + 1] - u[((size_t)k * NY + j) * (NX + 1) + i];
    float dv = v[((size_t)k * (NY + 1) + j + 1) * NX + i] - v[((size_t)k * (NY + 1) + j) * NX + i];
    float dw = rhof[k + 1] * w[c + (size_t)NX * NY] - rhof[k] * w[c];
    b[c] = h * (rho0[k] * (du + dv) + dw);
}

extern "C" __global__ void smooth(float* phi, const float* b, const float* rho0, const float* rhof, int NX, int NY, int NZ, int colour) {
    IDX;
    if (i >= NX || j >= NY || k >= NZ || ((i + j + k) & 1) != colour) return;
    size_t sy = (size_t)NX, sz = (size_t)NX * NY;
    size_t c = (size_t)k * sz + (size_t)j * sy + i;
    float a = rho0[k], aN = rhof[k + 1], aS = k > 0 ? rhof[k] : 0.0f;
    float sum = 0.0f, diag = aS;
    if (i > 0) { sum += a * phi[c - 1]; diag += a; } else diag += 2.0f * a;
    if (i < NX - 1) { sum += a * phi[c + 1]; diag += a; } else diag += 2.0f * a;
    if (j > 0) { sum += a * phi[c - sy]; diag += a; } else diag += 2.0f * a;
    if (j < NY - 1) { sum += a * phi[c + sy]; diag += a; } else diag += 2.0f * a;
    if (k > 0) sum += aS * phi[c - sz];
    if (k < NZ - 1) { sum += aN * phi[c + sz]; diag += aN; } else diag += 2.0f * aN;
    phi[c] = (sum - b[c]) / diag;
}

extern "C" __global__ void residual(float* res, const float* phi, const float* b, const float* rho0, const float* rhof, int NX, int NY, int NZ) {
    IDX;
    if (i >= NX || j >= NY || k >= NZ) return;
    size_t sy = (size_t)NX, sz = (size_t)NX * NY;
    size_t c = (size_t)k * sz + (size_t)j * sy + i;
    float a = rho0[k], aN = rhof[k + 1], aS = k > 0 ? rhof[k] : 0.0f;
    float pc = phi[c];
    float l = a * ((i > 0 ? phi[c - 1] : -pc) + (i < NX - 1 ? phi[c + 1] : -pc) + (j > 0 ? phi[c - sy] : -pc) + (j < NY - 1 ? phi[c + sy] : -pc) - 4.0f * pc);
    if (k > 0) l += aS * (phi[c - sz] - pc);
    l += aN * ((k < NZ - 1 ? phi[c + sz] : -pc) - pc);
    res[c] = b[c] - l;
}

// Residual of the fine level to the right-hand side of the next coarser one (b carries h^2:
// four times the mean of the eight cells), and that level's phi to zero.
extern "C" __global__ void restrict_to(float* bc, float* phic, const float* res, int NX, int NY, int NZ) {
    IDX;
    int cx = NX / 2, cy = NY / 2, cz = NZ / 2;
    if (i >= cx || j >= cy || k >= cz) return;
    size_t sy = (size_t)NX, sz = (size_t)NX * NY;
    const float* p = res + (size_t)(2 * k) * sz + (size_t)(2 * j) * sy + 2 * i;
    float s = p[0] + p[1] + p[sy] + p[sy + 1] + p[sz] + p[sz + 1] + p[sz + sy] + p[sz + sy + 1];
    size_t c = ((size_t)k * cy + j) * cx + i;
    bc[c] = 0.5f * s;
    phic[c] = 0.0f;
}

extern "C" __global__ void prolong_add(float* phi, const float* phic, int NX, int NY, int NZ) {
    IDX;
    if (i >= NX || j >= NY || k >= NZ) return;
    phi[((size_t)k * NY + j) * NX + i] += samp(phic, NX / 2, NY / 2, NZ / 2, ((float)i + 0.5f) * 0.5f - 0.5f, ((float)j + 0.5f) * 0.5f - 0.5f, ((float)k + 0.5f) * 0.5f - 0.5f);
}

// v -= grad phi (ih = 1 / h).
extern "C" __global__ void project(float* u, float* v, float* w, const float* phi, int NX, int NY, int NZ, float ih) {
    IDX;
    if (i > NX || j > NY || k > NZ) return;
    size_t sy = (size_t)NX, sz = (size_t)NX * NY;
    if (j < NY && k < NZ) {
        size_t c = ((size_t)k * NY + j) * (NX + 1) + i;
        size_t p = (size_t)k * sz + (size_t)j * sy;
        if (i == 0) u[c] -= ih * 2.0f * phi[p];
        else if (i < NX) u[c] -= ih * (phi[p + i] - phi[p + i - 1]);
        else u[c] += ih * 2.0f * phi[p + NX - 1];
    }
    if (i < NX && k < NZ) {
        size_t c = ((size_t)k * (NY + 1) + j) * NX + i;
        size_t p = (size_t)k * sz + i;
        if (j == 0) v[c] -= ih * 2.0f * phi[p];
        else if (j < NY) v[c] -= ih * (phi[p + (size_t)j * sy] - phi[p + (size_t)(j - 1) * sy]);
        else v[c] += ih * 2.0f * phi[p + (size_t)(NY - 1) * sy];
    }
    if (i < NX && j < NY) {
        size_t c = (size_t)k * sz + (size_t)j * sy + i;
        if (k == 0) w[c] = 0.0f;
        else if (k < NZ) w[c] -= ih * (phi[c] - phi[c - sz]);
        else w[c] += ih * 2.0f * phi[c - sz];
    }
}

// Per level k of the grid: the largest speed, the largest |b|, and how far from the axis and
// whether at all there is cloud (something to see) in it.
extern "C" __global__ void layer_stats(float* out, const float* u, const float* v, const float* w, const float* b, const float* sm, const float* du, const float* qc,
                                       int NX, int NY, int NZ) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= NZ) return;
    float m = 0.0f, d = 0.0f, r2 = 0.0f;
    float cx = 0.5f * (float)NX, cy = 0.5f * (float)NY;
    for (int j = 0; j < NY; ++j)
        for (int i = 0; i < NX; ++i) {
            size_t c = ((size_t)k * NY + j) * NX + i;
            float uc = u[((size_t)k * NY + j) * (NX + 1) + i], vc = v[((size_t)k * (NY + 1) + j) * NX + i], wc = w[c];
            m = fmaxf(m, fmaxf(fabsf(uc), fmaxf(fabsf(vc), fabsf(wc))));
            d = fmaxf(d, fabsf(b[c]));
            if (sm[c] > 0.01f || qc[c] > 2e-5f) {
                float x = (float)i + 0.5f - cx, y = (float)j + 0.5f - cy;
                r2 = fmaxf(r2, x * x + y * y);
            }
        }
    out[3 * k] = m;
    out[3 * k + 1] = d;
    out[3 * k + 2] = r2;
}

// The grid made twice as coarse and twice as wide and tall (the ground and the axis stay where
// they are): a field (nx x ny x nz samples at (i + ox, j + oy, k + oz)) of the new grid from the
// old one's, the mean of the old samples it covers; outside the old grid the air at rest (`bg`,
// per level of the new field).
extern "C" __global__ void regrid(float* dst, const float* src, const float* bg, int NX, int NY, int NZ, int nx, int ny, int nz, float ox, float oy, float oz) {
    IDX;
    if (i >= nx || j >= ny || k >= nz) return;
    // the new sample's place in the old grid's units
    float X = 2.0f * ((float)i + ox) - 0.5f * (float)NX, Y = 2.0f * ((float)j + oy) - 0.5f * (float)NY, Z = 2.0f * ((float)k + oz);
    float out = bg[k];
    if (X > 1.0f && Y > 1.0f && X < (float)NX - 1.0f && Y < (float)NY - 1.0f && Z < (float)NZ - 1.0f) {
        float s = 0.0f;
        for (int n = 0; n < 8; ++n)
            s += samp(src, nx, ny, nz, X + ((n & 1) ? 0.5f : -0.5f) - ox, Y + ((n & 2) ? 0.5f : -0.5f) - oy, Z + ((n & 4) ? 0.5f : -0.5f) - oz);
        out = 0.125f * s;
    }
    dst[((size_t)k * ny + j) * nx + i] = out;
}

// What the renderer draws, 8 bits each (square-root coded): the fireball's residue (0..1), dust
// (0..8 g/m^3), cloud water (0..4 g/m^3), temperature (250..4250 K).
extern "C" __global__ void pack(unsigned int* out, const float* sm, const float* du, const float* qc, const float* th, const float* pi0, const float* rho0, int NX, int NY, int NZ) {
    IDX;
    if (i >= NX || j >= NY || k >= NZ) return;
    size_t c = ((size_t)k * NY + j) * NX + i;
    unsigned int r = (unsigned int)(sqrtf(fminf(fmaxf(sm[c], 0.0f), 1.0f)) * 255.0f + 0.5f);
    unsigned int g = (unsigned int)(sqrtf(fminf(fmaxf(du[c] / 8e-3f, 0.0f), 1.0f)) * 255.0f + 0.5f);
    unsigned int bl = (unsigned int)(sqrtf(fminf(fmaxf(qc[c] * rho0[k] / 4e-3f, 0.0f), 1.0f)) * 255.0f + 0.5f);
    unsigned int a = (unsigned int)(sqrtf(fminf(fmaxf((th[c] * pi0[k] - 250.0f) / 4000.0f, 0.0f), 1.0f)) * 255.0f + 0.5f);
    out[c] = r | g << 8 | bl << 16 | a << 24;
}

// After a regrid: the dust the blast and the flash raised lies on the ground beyond the old
// grid too (half its width `inner`, m): laid there as at the start (a layer some 70 m deep,
// thinning to nothing at `radius`, patchy).
extern "C" __global__ void seed_dust(float* du, int NX, int NY, int NZ, float h, float inner, float radius) {
    IDX;
    if (i >= NX || j >= NY || k >= NZ) return;
    float x = ((float)i + 0.5f - 0.5f * (float)NX) * h, y = ((float)j + 0.5f - 0.5f * (float)NY) * h, z = ((float)k + 0.5f) * h;
    if (fmaxf(fabsf(x), fabsf(y)) < inner || z > 600.0f) return;
    float r = sqrtf(x * x + y * y) / radius;
    unsigned int n = (unsigned int)(i * 73856093) ^ (unsigned int)(j * 19349663) ^ (unsigned int)(k * 83492791);
    n = (n ^ (n >> 13)) * 0x5bd1e995u;
    float patch = 0.6f + 0.8f * (float)(n >> 8) / 16777216.0f;
    du[((size_t)k * NY + j) * NX + i] = 8e-3f * expf(-z / 70.0f) * fmaxf(1.0f - r * r, 0.0f) * patch;
}

// ---- the cloud's own shadow, for the renderer: how much cloud lies between each cell and the
// sun, and straight above and below it. Worked out here once per frame of the cloud, not by
// every pixel of the picture.
#define KS 0.10f
#define KD 30.0f
#define KW 150.0f

// Extinction (1/m) per cell, as shaders/nuke.glsl has it.
extern "C" __global__ void extinction(float* ext, const float* sm, const float* du, const float* qc, const float* th, const float* pi0, const float* rho0, int NX, int NY, int NZ) {
    IDX;
    if (i >= NX || j >= NY || k >= NZ) return;
    size_t c = ((size_t)k * NY + j) * NX + i;
    // (smoke only where the gas has cooled below ~2000 K: nuke.glsl nukeExt)
    float x = fminf(fmaxf((th[c] * pi0[k] - 1300.0f) / 900.0f, 0.0f), 1.0f);
    ext[c] = KS * sm[c] * (1.0f - x * x * (3.0f - 2.0f * x)) + KD * du[c] + KW * qc[c] * rho0[k];
}

// One slice of the sweep towards the sun: the optical depth of a cell is that of the point one
// slice nearer the sun on its ray (in the slice before, between its cells) plus its own share.
// `axis`: the grid axis the sweep runs along (the sun's strongest), `s`: this slice, `prev`: the
// slice before it (nearer the sun; < 0: none), (la, lb): the sun's direction along the two
// other axes per slice step, `len`: the path through a cell (m).
extern "C" __global__ void sun_slice(float* tau, const float* ext, int NX, int NY, int NZ, int axis, int s, int prev, float la, float lb, float len) {
    int a = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y * blockDim.y + threadIdx.y;
    int n[3] = {NX, NY, NZ};
    int ia = (axis + 1) % 3, ib = (axis + 2) % 3;
    if (a >= n[ia] || b >= n[ib]) return;
    int idx[3];
    idx[axis] = s; idx[ia] = a; idx[ib] = b;
    size_t c = ((size_t)idx[2] * NY + idx[1]) * NX + idx[0];
    float up = 0.0f;
    if (prev >= 0) {
        float fa = (float)a + la, fb = (float)b + lb;
        if (fa >= 0.0f && fb >= 0.0f && fa <= (float)(n[ia] - 1) && fb <= (float)(n[ib] - 1)) {
            int a0 = min((int)fa, n[ia] - 2), b0 = min((int)fb, n[ib] - 2);
            float ta = fa - (float)a0, tb = fb - (float)b0;
            float v[4];
            for (int q = 0; q < 4; ++q) {
                idx[axis] = prev; idx[ia] = a0 + (q & 1); idx[ib] = b0 + (q >> 1);
                v[q] = tau[((size_t)idx[2] * NY + idx[1]) * NX + idx[0]];
            }
            up = (v[0] * (1.0f - ta) + v[1] * ta) * (1.0f - tb) + (v[2] * (1.0f - ta) + v[3] * ta) * tb;
        }
    }
    tau[c] = up + ext[c] * len;
}

// The depth of cloud straight above (dir = 1) or below (dir = -1) every cell: one thread a column.
extern "C" __global__ void column_depth(float* tau, const float* ext, int NX, int NY, int NZ, float h, int dir) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= NX || j >= NY) return;
    float acc = 0.0f;
    for (int n = 0; n < NZ; ++n) {
        int k = dir > 0 ? NZ - 1 - n : n;
        size_t c = ((size_t)k * NY + j) * NX + i;
        acc += 0.5f * ext[c] * h;
        tau[c] = acc;
        acc += 0.5f * ext[c] * h;
    }
}

// For the renderer, 8 bits each: exp(-tau / 4) towards the sun, above and below.
extern "C" __global__ void pack_light(unsigned int* out, const float* sun, const float* up, const float* down, int NX, int NY, int NZ) {
    IDX;
    if (i >= NX || j >= NY || k >= NZ) return;
    size_t c = ((size_t)k * NY + j) * NX + i;
    unsigned int r = (unsigned int)(expf(-0.25f * sun[c]) * 255.0f + 0.5f);
    unsigned int g = (unsigned int)(expf(-0.25f * up[c]) * 255.0f + 0.5f);
    unsigned int b = (unsigned int)(expf(-0.25f * down[c]) * 255.0f + 0.5f);
    out[c] = r | g << 8 | b << 16 | 255u << 24;
}

// The blast front raises dust where it passes over the ground (and the flash has loosened the
// surface before it): in the ring it has crossed since the last step (r0 < r <= r1, m from
// ground zero), a billowing layer some tens of metres deep, thick where the blast is strong
// (inside `rdense`, about 6 psi) and thin out to `rmax`; patchy.
extern "C" __global__ void blast_dust(float* du, int NX, int NY, int NZ, float h, float r0, float r1, float rdense, float rmax, float amount) {
    IDX;
    if (i >= NX || j >= NY || k >= NZ) return;
    float x = ((float)i + 0.5f - 0.5f * (float)NX) * h, y = ((float)j + 0.5f - 0.5f * (float)NY) * h, z = ((float)k + 0.5f) * h;
    float r = sqrtf(x * x + y * y);
    if (r <= r0 || r > r1 || r > rmax || z > 400.0f) return;
    // value noise over ~120 m and ~35 m: billows and gaps
    float n = 0.0f, amp = 0.65f, sc = 120.0f;
    for (int o = 0; o < 2; ++o) {
        float fx = x / sc + 311.0f, fy = y / sc + 173.0f;
        int ix = (int)floorf(fx), iy = (int)floorf(fy);
        float tx = fx - (float)ix, ty = fy - (float)iy;
        tx = tx * tx * (3.0f - 2.0f * tx); ty = ty * ty * (3.0f - 2.0f * ty);
        float v[4];
        for (int q = 0; q < 4; ++q) {
            unsigned int m = (unsigned int)((ix + (q & 1)) * 73856093) ^ (unsigned int)((iy + (q >> 1)) * 19349663) ^ (unsigned int)(o * 83492791);
            m = (m ^ (m >> 13)) * 0x5bd1e995u; m ^= m >> 15;
            v[q] = (float)(m & 0xFFFFFF) / 16777216.0f;
        }
        n += amp * ((v[0] * (1.0f - tx) + v[1] * tx) * (1.0f - ty) + (v[2] * (1.0f - tx) + v[3] * tx) * ty);
        amp = 0.35f; sc = 35.0f;
    }
    float strong = 1.0f - fminf(r / rdense, 1.0f);
    float far = fmaxf(1.0f - r / rmax, 0.0f);
    float dens = amount * (strong * strong * 0.85f + 0.15f * far) * fmaxf(n * 2.2f - 0.6f, 0.0f);
    float depth = 12.0f + 70.0f * n * (0.3f + 0.7f * strong);
    size_t c = ((size_t)k * NY + j) * NX + i;
    du[c] = fmaxf(du[c], dens * expf(-z / depth));
}

// Where there is cloud, widened by `rad` cells along one axis (three passes, one per axis, make
// a box): the renderer steps through the air round the cloud without looking any closer.
extern "C" __global__ void dilate(float* dst, const float* src, int NX, int NY, int NZ, int axis, int rad) {
    IDX;
    if (i >= NX || j >= NY || k >= NZ) return;
    int n[3] = {NX, NY, NZ}, p[3] = {i, j, k};
    float m = 0.0f;
    for (int d = -rad; d <= rad; ++d) {
        int q[3] = {p[0], p[1], p[2]};
        q[axis] = min(max(p[axis] + d, 0), n[axis] - 1);
        m = fmaxf(m, src[((size_t)q[2] * NY + q[1]) * NX + q[0]]);
    }
    dst[((size_t)k * NY + j) * NX + i] = m;
}

// As pack_light, with the widened cloud in the fourth byte (255: cloud within two cells).
extern "C" __global__ void pack_light_occ(unsigned int* out, const float* sun, const float* up, const float* down, const float* occ, int NX, int NY, int NZ) {
    IDX;
    if (i >= NX || j >= NY || k >= NZ) return;
    size_t c = ((size_t)k * NY + j) * NX + i;
    unsigned int r = (unsigned int)(expf(-0.25f * sun[c]) * 255.0f + 0.5f);
    unsigned int g = (unsigned int)(expf(-0.25f * up[c]) * 255.0f + 0.5f);
    unsigned int b = (unsigned int)(expf(-0.25f * down[c]) * 255.0f + 0.5f);
    out[c] = r | g << 8 | b << 16 | (occ[c] > 1e-5f ? 255u : 0u) << 24;
}

// What the renderer has to look at: anything that dims light, and gas hot enough to glow.
extern "C" __global__ void occ_source(float* dst, const float* ext, const float* sm, const float* th, const float* pi0, int NX, int NY, int NZ) {
    IDX;
    if (i >= NX || j >= NY || k >= NZ) return;
    size_t c = ((size_t)k * NY + j) * NX + i;
    dst[c] = ext[c] + (th[c] * pi0[k] > 1200.0f ? sm[c] : 0.0f);
}

// `eddy`, from the staggered speeds themselves (30 reads a cell instead of 18 interpolations).
#define UU(i, j, k) u[((size_t)(k) * NY + (j)) * (NX + 1) + (i)]
#define VV(i, j, k) v[((size_t)(k) * (NY + 1) + (j)) * NX + (i)]
#define WW(i, j, k) w[((size_t)(k) * NY + (j)) * NX + (i)]
#define UC(i, j, k) (0.5f * (UU(i, j, k) + UU((i) + 1, j, k)))
#define VC(i, j, k) (0.5f * (VV(i, j, k) + VV(i, (j) + 1, k)))
#define WC(i, j, k) (0.5f * (WW(i, j, k) + WW(i, j, (k) + 1)))
extern "C" __global__ void eddy2(float* K, const float* u, const float* v, const float* w, const float* th, int NX, int NY, int NZ, float h, float cs, float kmax) {
    IDX;
    if (i >= NX || j >= NY || k >= NZ) return;
    size_t c = ((size_t)k * NY + j) * NX + i;
    int im = max(i - 1, 0), ip = min(i + 1, NX - 1), jm = max(j - 1, 0), jp = min(j + 1, NY - 1), km = max(k - 1, 0), kp = min(k + 1, NZ - 1);
    float ih = 1.0f / h;
    float ix = ih / (float)max(ip - im, 1), iy = ih / (float)max(jp - jm, 1), iz = ih / (float)max(kp - km, 1);
    float dudx = (UU(i + 1, j, k) - UU(i, j, k)) * ih, dvdy = (VV(i, j + 1, k) - VV(i, j, k)) * ih, dwdz = (WW(i, j, k + 1) - WW(i, j, k)) * ih;
    float dudy = (UC(i, jp, k) - UC(i, jm, k)) * iy, dudz = (UC(i, j, kp) - UC(i, j, km)) * iz;
    float dvdx = (VC(ip, j, k) - VC(im, j, k)) * ix, dvdz = (VC(i, j, kp) - VC(i, j, km)) * iz;
    float dwdx = (WC(ip, j, k) - WC(im, j, k)) * ix, dwdy = (WC(i, jp, k) - WC(i, jm, k)) * iy;
    float a = dudy + dvdx, b = dudz + dwdx, d = dvdz + dwdy;
    float S2 = 2.0f * (dudx * dudx + dvdy * dvdy + dwdz * dwdz) + a * a + b * b + d * d;
    size_t sz = (size_t)NX * NY;
    float N2 = G * (th[c + (size_t)(kp - k) * sz] - th[c - (size_t)(k - km) * sz]) / ((float)max(kp - km, 1) * h * th[c]);
    float stab = sqrtf(fminf(fmaxf(1.0f - 4.0f * N2 / fmaxf(S2, 1e-8f), 0.0f), 9.0f));
    float l = cs * h;
    K[c] = fminf(l * l * sqrtf(S2) * stab, kmax);
}
