//! The mushroom cloud's fluid solver: Rust driving CUDA (cudarc: the driver API, kernels compiled
//! at start-up by NVRTC from nuke_sim.cu). A three-dimensional large-eddy simulation: the
//! fireball's hot bubble rises through the layered atmosphere, breaks into turbulence, rolls up
//! into a vortex ring, draws the dust the afterwinds lift into its stem, condenses the moist air
//! it carries up and stops and spreads where it is no lighter than the air around it. Nothing of
//! that is scripted: it is what the equations do with a hot bubble. The grid grows with the cloud
//! (each time it nears the edges the grid is made twice as coarse and twice as large), so the
//! cloud is resolved alike from the first second to the tenth minute.

use anyhow::{anyhow, Result};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use std::sync::Arc;

/// The standard atmosphere at altitude z (m above sea level): temperature (K), pressure (Pa),
/// density (kg/m^3), potential temperature (K), Exner function.
pub fn air(z: f32) -> [f32; 5] {
    const P0: f32 = 101_325.0;
    const R: f32 = 287.05;
    let z = z.max(0.0);
    let (t, p) = if z < 11_000.0 {
        let t = 288.15 - 0.0065 * z;
        (t, P0 * (t / 288.15).powf(9.81 / (R * 0.0065)))
    } else {
        let p11 = P0 * (216.65f32 / 288.15).powf(9.81 / (R * 0.0065));
        if z < 20_000.0 {
            (216.65, p11 * (-(z - 11_000.0) * 9.81 / (R * 216.65)).exp())
        } else {
            let p20 = p11 * (-9_000.0 * 9.81 / (R * 216.65)).exp();
            let t = 216.65 + 0.001 * (z - 20_000.0);
            (t, p20 * (t / 216.65).powf(-9.81 / (R * 0.001)))
        }
    };
    let pi = (p / 100_000.0).powf(0.2857);
    [t, p, p / (R * t), t / pi, pi]
}

/// Relative humidity with height (m above sea level): a moist boundary layer, drier air above
/// it, a moist layer in the middle troposphere and a thin one under the tropopause, a dry
/// stratosphere. Where the cloud lifts these the water condenses: its skirts and its cap.
pub fn humidity(z: f32) -> f32 {
    let bump = |c: f32, w: f32| (-((z - c) / w).powi(2)).exp();
    let base = if z < 1500.0 { 0.62 } else if z < 3000.0 { 0.62 - 0.22 * (z - 1500.0) / 1500.0 } else { 0.40 };
    let trop = 1.0 - ((z - 10_500.0) / 1500.0).clamp(0.0, 1.0);
    ((base + 0.38 * bump(5600.0, 500.0) + 0.3 * bump(9300.0, 600.0)) * trop + 0.03).min(0.95)
}

fn q_sat(t: f32, p: f32) -> f32 {
    let es = 610.94 * (17.625 * (t - 273.15) / (t - 30.11)).exp();
    0.622 * es / (p - es)
}

/// Smooth noise in [0, 1] (value noise on a unit lattice).
fn noise3(p: [f32; 3]) -> f32 {
    let h = |x: i32, y: i32, z: i32| {
        let mut n = (x as u32).wrapping_mul(0x8DA6_B343) ^ (y as u32).wrapping_mul(0xD816_3841) ^ (z as u32).wrapping_mul(0xCB1A_B31F);
        n ^= n >> 13;
        n = n.wrapping_mul(0x5BD1_E995);
        n ^= n >> 15;
        n as f32 / u32::MAX as f32
    };
    let c = [p[0].floor(), p[1].floor(), p[2].floor()];
    let f: Vec<f32> = (0..3).map(|k| { let t = p[k] - c[k]; t * t * (3.0 - 2.0 * t) }).collect();
    let (x, y, z) = (c[0] as i32, c[1] as i32, c[2] as i32);
    let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
    l(
        l(l(h(x, y, z), h(x + 1, y, z), f[0]), l(h(x, y + 1, z), h(x + 1, y + 1, z), f[0]), f[1]),
        l(l(h(x, y, z + 1), h(x + 1, y, z + 1), f[0]), l(h(x, y + 1, z + 1), h(x + 1, y + 1, z + 1), f[0]), f[1]),
        f[2],
    )
}

struct Level {
    n: [usize; 3],
    phi: CudaSlice<f32>,
    b: CudaSlice<f32>,
    res: CudaSlice<f32>,
    rho0: CudaSlice<f32>,
    rhof: CudaSlice<f32>,
}

struct Kernels {
    advect: CudaFunction,
    maccormack: CudaFunction,
    forces: CudaFunction,
    drag: CudaFunction,
    thermo: CudaFunction,
    surface: CudaFunction,
    eddy: CudaFunction,
    diffuse: CudaFunction,
    divergence: CudaFunction,
    smooth: CudaFunction,
    residual: CudaFunction,
    restrict_to: CudaFunction,
    prolong_add: CudaFunction,
    project: CudaFunction,
    layer_stats: CudaFunction,
    regrid: CudaFunction,
    seed_dust: CudaFunction,
    blast_dust: CudaFunction,
    pack: CudaFunction,
    extinction: CudaFunction,
    sun_slice: CudaFunction,
    column_depth: CudaFunction,
    pack_light_occ: CudaFunction,
    dilate: CudaFunction,
    occ_source: CudaFunction,
}

macro_rules! launch {
    ($s:expr, $f:expr, $cfg:expr, $($a:expr),* $(,)?) => {{
        let mut b = $s.launch_builder($f);
        $( b.arg($a); )*
        unsafe { b.launch($cfg) }.map(|_| ()).map_err(|e| anyhow!("CUDA launch: {e:?}"))
    }};
}

fn cuda<T>(r: std::result::Result<T, cudarc::driver::DriverError>) -> Result<T> {
    r.map_err(|e| anyhow!("CUDA: {e:?}"))
}

/// What the burst leaves for the solver to start from.
#[derive(Clone, Copy, Debug)]
pub struct Start {
    /// yield, kilotons
    pub kt: f32,
    /// height of burst over the ground (m), and the ground's altitude (m above sea level)
    pub hob: f32,
    pub ground: f32,
    /// the hot bubble's radius (m) and its core temperature (K)
    pub radius: f32,
    pub temp: f32,
    /// how far out the blast and the flash have raised dust (m)
    pub dust_radius: f32,
}

/// The cloud as the renderer draws it: the grid's cells, their size (m), and per cell four bytes
/// (nuke_sim.cu `pack`: residue, dust, cloud water, temperature), x fastest, then y, then z.
pub struct Frame {
    pub n: [usize; 3],
    pub h: f32,
    pub time: f32,
    /// the cloud's top and its reach from the axis (m)
    pub top: f32,
    pub reach: f32,
    pub data: Vec<u8>,
    /// per cell: exp(-tau / 4) of the cloud between it and the sun, above it and below it
    pub light: Vec<u8>,
}

pub struct Sim {
    stream: Arc<CudaStream>,
    k: Kernels,
    /// cells in x, y, z; their size (m); the ground's altitude (m)
    pub n: [usize; 3],
    pub h: f32,
    ground: f32,
    dust_radius: f32,
    /// the blast front over the ground (m from ground zero) at a time of the solver's (s), how
    /// far it has come, and how far out it raises thick dust and any dust at all (m)
    pub front: Option<Box<dyn Fn(f32) -> f32 + Send>>,
    front_at: f32,
    pub dust_dense: f32,
    pub dust_max: f32,
    u: CudaSlice<f32>,
    v: CudaSlice<f32>,
    w: CudaSlice<f32>,
    u2: CudaSlice<f32>,
    v2: CudaSlice<f32>,
    w2: CudaSlice<f32>,
    th: CudaSlice<f32>,
    qv: CudaSlice<f32>,
    qc: CudaSlice<f32>,
    sm: CudaSlice<f32>,
    du: CudaSlice<f32>,
    sc: CudaSlice<f32>,
    fwd: CudaSlice<f32>,
    bck: CudaSlice<f32>,
    kt: CudaSlice<f32>,
    th0: CudaSlice<f32>,
    qv0: CudaSlice<f32>,
    pi0: CudaSlice<f32>,
    p0: CudaSlice<f32>,
    zeros: CudaSlice<f32>,
    levels: Vec<Level>,
    stats: CudaSlice<f32>,
    out: CudaSlice<u32>,
    /// seconds simulated
    pub time: f64,
    pub steps: u64,
    /// the fastest air (m/s), the largest divergence the last pressure solve left (1/s), the
    /// cloud's top and its reach from the axis (m), and how often the grid has been coarsened
    pub vmax: f32,
    pub div: f32,
    pub top: f32,
    pub reach: f32,
    pub regrids: u32,
    /// the direction to the sun in the grid's axes (east, north, up)
    pub sun: [f32; 3],
    /// the longest step allowed (s): playback lands its frames on their times
    pub dt_cap: f32,
}

fn cfg3(n: [usize; 3]) -> LaunchConfig {
    LaunchConfig { grid_dim: (n[0].div_ceil(8) as u32, n[1].div_ceil(8) as u32, n[2].div_ceil(8) as u32), block_dim: (8, 8, 8), shared_mem_bytes: 0 }
}

fn cfg2(nx: usize, ny: usize) -> LaunchConfig {
    LaunchConfig { grid_dim: (nx.div_ceil(16) as u32, ny.div_ceil(16) as u32, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 }
}

impl Sim {
    /// A grid of n cells (each a multiple of 16); it starts just large enough for the bubble.
    pub fn new(start: Start, n: [usize; 3]) -> Result<Self> {
        let ctx = cuda(CudaContext::new(0))?;
        let stream = ctx.default_stream();
        let ptx = cudarc::nvrtc::compile_ptx(include_str!("nuke_sim.cu")).map_err(|e| anyhow!("NVRTC: {e:?}"))?;
        let module = cuda(ctx.load_module(ptx))?;
        let f = |name: &str| module.load_function(name).map_err(|e| anyhow!("CUDA kernel {name}: {e:?}"));
        let k = Kernels {
            advect: f("advect")?,
            maccormack: f("maccormack")?,
            forces: f("forces")?,
            drag: f("drag")?,
            thermo: f("thermo")?,
            surface: f("surface")?,
            eddy: f("eddy2")?,
            diffuse: f("diffuse")?,
            divergence: f("divergence")?,
            smooth: f("smooth")?,
            residual: f("residual")?,
            restrict_to: f("restrict_to")?,
            prolong_add: f("prolong_add")?,
            project: f("project")?,
            layer_stats: f("layer_stats")?,
            regrid: f("regrid")?,
            seed_dust: f("seed_dust")?,
            blast_dust: f("blast_dust")?,
            pack: f("pack")?,
            extinction: f("extinction")?,
            sun_slice: f("sun_slice")?,
            column_depth: f("column_depth")?,
            pack_light_occ: f("pack_light_occ")?,
            dilate: f("dilate")?,
            occ_source: f("occ_source")?,
        };
        let [nx, ny, nz] = n;
        // (the bubble a fifth of the grid's width, with the ground and room above it in its height)
        let h = (4.4 * start.radius / nx as f32).max((start.hob + 2.6 * start.radius) / (0.8 * nz as f32));
        let cells = nx * ny * nz;
        let zeros = |len: usize| cuda(stream.alloc_zeros::<f32>(len));
        // the air at rest
        let col: Vec<[f32; 5]> = (0..nz).map(|kk| air(start.ground + (kk as f32 + 0.5) * h)).collect();
        // the burst's hot bubble (ragged: the fireball's surface is not smooth, and the lumps are
        // what the turbulence grows from), and the dust the blast and the flash have raised
        let (mut th, mut qv, mut sm, mut du) = (vec![0f32; cells], vec![0f32; cells], vec![0f32; cells], vec![0f32; cells]);
        let (cx, cy) = (0.5 * nx as f32 * h, 0.5 * ny as f32 * h);
        for kk in 0..nz {
            let (t_amb, th_amb) = (col[kk][0], col[kk][3]);
            let qv_amb = humidity(start.ground + (kk as f32 + 0.5) * h) * q_sat(col[kk][0], col[kk][1]);
            for j in 0..ny {
                for i in 0..nx {
                    let c = (kk * ny + j) * nx + i;
                    let p = [(i as f32 + 0.5) * h - cx, (j as f32 + 0.5) * h - cy, (kk as f32 + 0.5) * h];
                    let rel = [p[0], p[1], p[2] - start.hob];
                    let dist = (rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2]).sqrt();
                    let dir = if dist > 1.0 { [rel[0] / dist, rel[1] / dist, rel[2] / dist] } else { [0.0, 0.0, 1.0] };
                    let lump = 0.6 * noise3([dir[0] * 2.5 + 7.0, dir[1] * 2.5 + 3.0, dir[2] * 2.5 + 11.0]) + 0.4 * noise3([dir[0] * 7.0 + 1.0, dir[1] * 7.0 + 5.0, dir[2] * 7.0 + 9.0]);
                    let d = dist / (start.radius * (0.93 + 0.14 * lump));
                    let fine = noise3([p[0] / 45.0, p[1] / 45.0, p[2] / 45.0]);
                    let hot = (-d.powi(3)).exp() * (0.9 + 0.2 * fine);
                    th[c] = th_amb * (1.0 + hot * (start.temp / t_amb - 1.0));
                    qv[c] = qv_amb;
                    // (the fireball's own matter is in its core; the air the shock has heated
                    // round it is clean)
                    sm[c] = (-(d / 0.8).powi(6)).exp();
                    let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
                    let patch = 0.4 + 1.2 * noise3([p[0] / 140.0, p[1] / 140.0, 3.0]);
                    // (a low layer, deepest under the burst, ragged at its rim)
                    // (under the burst the flash has already loosened and lifted the surface: a
                    // thin layer; the rest is raised by the blast as it passes, blast_dust)
                    let rim = 1.9 * start.radius;
                    du[c] = 3.5e-3 * (-p[2] / 45.0).exp() * (1.0 - (r / rim).powi(2)).max(0.0) * patch;
                }
            }
        }
        let up = |v: &[f32]| cuda(stream.clone_htod(v));
        let big = (nx + 1) * (ny + 1) * (nz + 1);
        let mut sim = Sim {
            k,
            n,
            h,
            ground: start.ground,
            dust_radius: start.dust_radius,
            front: None,
            front_at: 0.0,
            dust_dense: 620.0 * start.kt.cbrt(),
            dust_max: 1300.0 * start.kt.cbrt(),
            u: zeros((nx + 1) * ny * nz)?,
            v: zeros(nx * (ny + 1) * nz)?,
            w: zeros(nx * ny * (nz + 1))?,
            u2: zeros((nx + 1) * ny * nz)?,
            v2: zeros(nx * (ny + 1) * nz)?,
            w2: zeros(nx * ny * (nz + 1))?,
            th: up(&th)?,
            qv: up(&qv)?,
            qc: zeros(cells)?,
            sm: up(&sm)?,
            du: up(&du)?,
            sc: zeros(cells)?,
            fwd: zeros(big)?,
            bck: zeros(big)?,
            kt: zeros(cells)?,
            th0: zeros(nz)?,
            qv0: zeros(nz)?,
            pi0: zeros(nz)?,
            p0: zeros(nz)?,
            zeros: zeros(nz + 1)?,
            levels: Vec::new(),
            stats: zeros(3 * nz)?,
            out: cuda(stream.alloc_zeros::<u32>(cells))?,
            stream,
            time: 0.0,
            steps: 0,
            vmax: 0.0,
            div: 0.0,
            top: start.hob + start.radius,
            reach: start.radius,
            regrids: 0,
            sun: [0.3, 0.3, 0.9],
            dt_cap: f32::INFINITY,
        };
        sim.set_base()?;
        Ok(sim)
    }

    /// The air at rest for the grid's present cell size: the profiles the kernels read, and the
    /// pressure solver's levels.
    fn set_base(&mut self) -> Result<()> {
        let [nx, ny, nz] = self.n;
        let (h, g, s) = (self.h, self.ground, self.stream.clone());
        let col: Vec<[f32; 5]> = (0..nz).map(|k| air(g + (k as f32 + 0.5) * h)).collect();
        let pick = |m: usize| -> Vec<f32> { col.iter().map(|a| a[m]).collect() };
        let qv0: Vec<f32> = col.iter().enumerate().map(|(k, a)| humidity(g + (k as f32 + 0.5) * h) * q_sat(a[0], a[1])).collect();
        cuda(s.memcpy_htod(&pick(3), &mut self.th0))?;
        cuda(s.memcpy_htod(&pick(4), &mut self.pi0))?;
        cuda(s.memcpy_htod(&pick(1), &mut self.p0))?;
        cuda(s.memcpy_htod(&qv0, &mut self.qv0))?;
        let first = self.levels.is_empty();
        let (mut l, mut ln, mut lh) = (0, [nx, ny, nz], h);
        loop {
            let rho0: Vec<f32> = (0..ln[2]).map(|k| air(g + (k as f32 + 0.5) * lh)[2]).collect();
            let rhof: Vec<f32> = (0..=ln[2]).map(|k| air(g + k as f32 * lh)[2]).collect();
            if first {
                let c = ln[0] * ln[1] * ln[2];
                self.levels.push(Level {
                    n: ln,
                    phi: cuda(s.alloc_zeros::<f32>(c))?,
                    b: cuda(s.alloc_zeros::<f32>(c))?,
                    res: cuda(s.alloc_zeros::<f32>(c))?,
                    rho0: cuda(s.clone_htod(&rho0))?,
                    rhof: cuda(s.clone_htod(&rhof))?,
                });
            } else {
                cuda(s.memcpy_htod(&rho0, &mut self.levels[l].rho0))?;
                cuda(s.memcpy_htod(&rhof, &mut self.levels[l].rhof))?;
                cuda(s.memset_zeros(&mut self.levels[l].phi))?;
            }
            if ln.iter().any(|v| v % 2 != 0) || *ln.iter().min().unwrap() <= 8 {
                break;
            }
            (l, ln, lh) = (l + 1, [ln[0] / 2, ln[1] / 2, ln[2] / 2], lh * 2.0);
        }
        Ok(())
    }

    /// Advance by one time step (as long as the fastest air allows).
    pub fn step(&mut self) -> Result<f32> {
        let [nxu, nyu, nzu] = self.n;
        let (nx, ny, nz, h) = (nxu as i32, nyu as i32, nzu as i32, self.h);
        // (the semi-Lagrangian scheme is stable beyond a cell a step: two cells, half the steps)
        let dt = (1.8 * h / self.vmax.max(1.0)).min((0.03 * h).min(1.0)).min(self.dt_cap);
        let s = self.stream.clone();
        let (dth, back) = (dt / h, -dt / h);
        // ---- carry everything with the flow (MacCormack: forward, back, correct)
        macro_rules! carry {
            ($dst:expr, $src:expr, $dn:expr, $o:expr, $fall:expr) => {{
                let (dn, o, fall, nofall): ([i32; 3], [f32; 3], f32, f32) = ($dn, $o, $fall, -$fall);
                let c = cfg3([dn[0] as usize, dn[1] as usize, dn[2] as usize]);
                launch!(s, &self.k.advect, c, &mut self.fwd, $src, &self.u, &self.v, &self.w, &nx, &ny, &nz, &dn[0], &dn[1], &dn[2], &o[0], &o[1], &o[2], &dth, &fall)?;
                launch!(s, &self.k.advect, c, &mut self.bck, &self.fwd, &self.u, &self.v, &self.w, &nx, &ny, &nz, &dn[0], &dn[1], &dn[2], &o[0], &o[1], &o[2], &back, &nofall)?;
                launch!(s, &self.k.maccormack, c, $dst, $src, &self.fwd, &self.bck, &self.u, &self.v, &self.w, &nx, &ny, &nz, &dn[0], &dn[1], &dn[2], &o[0], &o[1], &o[2], &dth, &fall)?;
            }};
        }
        let (du_, dv_, dw_, dc_) = ([nx + 1, ny, nz], [nx, ny + 1, nz], [nx, ny, nz + 1], [nx, ny, nz]);
        let (ou, ov, ow, oc) = ([0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0], [0.5f32, 0.5, 0.5]);
        carry!(&mut self.u2, &self.u, du_, ou, 0.0);
        carry!(&mut self.v2, &self.v, dv_, ov, 0.0);
        carry!(&mut self.w2, &self.w, dw_, ow, 0.0);
        macro_rules! scalar {
            ($f:ident, $fall:expr) => {{
                carry!(&mut self.sc, &self.$f, dc_, oc, $fall);
                std::mem::swap(&mut self.$f, &mut self.sc);
            }};
        }
        scalar!(th, 0.0);
        // (vapour, cloud water and dust: the plain step, a third of the work; their fields are
        // smooth or re-made every step by condensation)
        macro_rules! plain {
            ($f:ident, $fall:expr) => {{
                let fall: f32 = $fall;
                launch!(s, &self.k.advect, cfg3(self.n), &mut self.sc, &self.$f, &self.u, &self.v, &self.w, &nx, &ny, &nz, &dc_[0], &dc_[1], &dc_[2], &oc[0], &oc[1], &oc[2], &dth, &fall)?;
                std::mem::swap(&mut self.$f, &mut self.sc);
            }};
        }
        plain!(qv, 0.0);
        plain!(qc, 0.0);
        scalar!(sm, 0.0);
        plain!(du, 0.6); // (the fine dust that stays up sinks at well under a metre a second)
        std::mem::swap(&mut self.u, &mut self.u2);
        std::mem::swap(&mut self.v, &mut self.v2);
        std::mem::swap(&mut self.w, &mut self.w2);
        let cells = cfg3(self.n);
        // ---- mixing below the grid's scale (Smagorinsky)
        {
            let (cs, kmax, dtk) = (0.21f32, 0.15 * h * h / dt, dt / (h * h));
            launch!(s, &self.k.eddy, cells, &mut self.kt, &self.u, &self.v, &self.w, &self.th, &nx, &ny, &nz, &h, &cs, &kmax)?;
            macro_rules! mix {
                ($f:ident, $tmp:ident, $dn:expr, $o:expr) => {{
                    let (dn, o): ([i32; 3], [f32; 3]) = ($dn, $o);
                    launch!(s, &self.k.diffuse, cfg3([dn[0] as usize, dn[1] as usize, dn[2] as usize]), &mut self.$tmp, &self.$f, &self.kt, &nx, &ny, &nz, &dn[0], &dn[1], &dn[2], &o[0], &o[1], &o[2], &dtk)?;
                    std::mem::swap(&mut self.$f, &mut self.$tmp);
                }};
            }
            mix!(u, u2, du_, ou);
            mix!(v, v2, dv_, ov);
            mix!(w, w2, dw_, ow);
            mix!(th, sc, dc_, oc);
            mix!(sm, sc, dc_, oc);
        }
        // ---- heat, water, dust, weight
        launch!(s, &self.k.thermo, cells, &mut self.th, &mut self.qv, &mut self.qc, &self.pi0, &self.p0, &nx, &ny, &nz, &dt)?;
        let (thresh, rate, cap) = (8.0f32, 8e-6f32, 8e-3f32);
        launch!(s, &self.k.surface, cfg2(nxu, nyu), &mut self.du, &self.u, &self.v, &nx, &ny, &dt, &h, &thresh, &rate, &cap)?;
        // the blast front raises dust in the ring it has crossed in this step
        if let Some(front) = &self.front {
            let r1 = front(self.time as f32 + dt);
            if r1 > self.front_at {
                let (r0, dense, far, amount) = (self.front_at, self.dust_dense, self.dust_max, 3.5e-3f32);
                launch!(s, &self.k.blast_dust, cells, &mut self.du, &nx, &ny, &nz, &h, &r0, &r1, &dense, &far, &amount)?;
                self.front_at = r1;
            }
        }
        let ks = (18_000.0 - self.ground) / h;
        launch!(s, &self.k.forces, cfg3([nxu, nyu, nzu + 1]), &mut self.w, &self.th, &self.qv, &self.qc, &self.du, &self.th0, &self.qv0, &self.levels[0].rho0, &nx, &ny, &nz, &dt, &ks)?;
        launch!(s, &self.k.drag, cfg2(nxu + 1, nyu + 1), &mut self.u, &mut self.v, &nx, &ny, &dt, &h)?;
        // ---- pressure: the flow made divergence free again
        self.pressure(2)?;
        // ---- what the next step needs to know
        {
            let l = &mut self.levels[0];
            launch!(s, &self.k.divergence, cells, &mut l.b, &self.u, &self.v, &self.w, &l.rho0, &l.rhof, &nx, &ny, &nz, &h)?;
            launch!(s, &self.k.layer_stats, LaunchConfig::for_num_elems(nzu as u32), &mut self.stats, &self.u, &self.v, &self.w, &l.b, &self.sm, &self.du, &self.qc, &nx, &ny, &nz)?;
        }
        let st = cuda(s.clone_dtoh(&self.stats))?;
        self.vmax = st.chunks(3).fold(0.0, |a: f32, r| a.max(r[0]));
        self.div = st.chunks(3).fold(0.0, |a: f32, r| a.max(r[1])) / (h * h);
        self.top = st.chunks(3).enumerate().filter(|(_, r)| r[2] > 0.0).map(|(k, _)| (k as f32 + 1.0) * h).fold(0.0, f32::max);
        self.reach = st.chunks(3).fold(0.0, |a: f32, r| a.max(r[2])).sqrt() * h;
        self.time += dt as f64;
        self.steps += 1;
        // the cloud nears the grid's edges: a grid twice as large
        if (self.top > 0.8 * nzu as f32 * h || self.reach > 0.42 * nxu as f32 * h) && nxu as f32 * h < 22_000.0 {
            self.regrid()?;
        }
        Ok(dt)
    }

    fn pressure(&mut self, cycles: usize) -> Result<()> {
        let s = self.stream.clone();
        let [nxu, nyu, nzu] = self.n;
        let (nx, ny, nz, h) = (nxu as i32, nyu as i32, nzu as i32, self.h);
        {
            let l = &mut self.levels[0];
            launch!(s, &self.k.divergence, cfg3(self.n), &mut l.b, &self.u, &self.v, &self.w, &l.rho0, &l.rhof, &nx, &ny, &nz, &h)?;
        }
        for _ in 0..cycles {
            self.vcycle(0)?;
        }
        let ih = 1.0 / h;
        launch!(s, &self.k.project, cfg3([nxu + 1, nyu + 1, nzu + 1]), &mut self.u, &mut self.v, &mut self.w, &self.levels[0].phi, &nx, &ny, &nz, &ih)
    }

    fn sweeps(&mut self, l: usize, count: usize) -> Result<()> {
        let s = self.stream.clone();
        let lv = &mut self.levels[l];
        let (nx, ny, nz) = (lv.n[0] as i32, lv.n[1] as i32, lv.n[2] as i32);
        let c = cfg3(lv.n);
        for _ in 0..count {
            for colour in [0i32, 1] {
                launch!(s, &self.k.smooth, c, &mut lv.phi, &lv.b, &lv.rho0, &lv.rhof, &nx, &ny, &nz, &colour)?;
            }
        }
        Ok(())
    }

    fn vcycle(&mut self, l: usize) -> Result<()> {
        if l + 1 == self.levels.len() {
            return self.sweeps(l, 20);
        }
        self.sweeps(l, 2)?;
        let s = self.stream.clone();
        {
            let (a, b) = self.levels.split_at_mut(l + 1);
            let (f, c) = (&mut a[l], &mut b[0]);
            let (nx, ny, nz) = (f.n[0] as i32, f.n[1] as i32, f.n[2] as i32);
            launch!(s, &self.k.residual, cfg3(f.n), &mut f.res, &f.phi, &f.b, &f.rho0, &f.rhof, &nx, &ny, &nz)?;
            launch!(s, &self.k.restrict_to, cfg3(c.n), &mut c.b, &mut c.phi, &f.res, &nx, &ny, &nz)?;
        }
        self.vcycle(l + 1)?;
        {
            let (a, b) = self.levels.split_at_mut(l + 1);
            let (f, c) = (&mut a[l], &b[0]);
            let (nx, ny, nz) = (f.n[0] as i32, f.n[1] as i32, f.n[2] as i32);
            launch!(s, &self.k.prolong_add, cfg3(f.n), &mut f.phi, &c.phi, &nx, &ny, &nz)?;
        }
        self.sweeps(l, 2)
    }

    /// The grid made twice as coarse and twice as large (nuke_sim.cu `regrid`).
    fn regrid(&mut self) -> Result<()> {
        let s = self.stream.clone();
        let [nxu, nyu, nzu] = self.n;
        let (nx, ny, nz) = (nxu as i32, nyu as i32, nzu as i32);
        self.h *= 2.0;
        self.set_base()?; // (the air at rest on the new grid: what lies outside the old one)
        macro_rules! re {
            ($f:ident, $tmp:ident, $bg:expr, $dn:expr, $o:expr) => {{
                let (dn, o): ([i32; 3], [f32; 3]) = ($dn, $o);
                launch!(s, &self.k.regrid, cfg3([dn[0] as usize, dn[1] as usize, dn[2] as usize]), &mut self.$tmp, &self.$f, $bg, &nx, &ny, &nz, &dn[0], &dn[1], &dn[2], &o[0], &o[1], &o[2])?;
                std::mem::swap(&mut self.$f, &mut self.$tmp);
            }};
        }
        re!(u, u2, &self.zeros, [nx + 1, ny, nz], [0.0, 0.5, 0.5]);
        re!(v, v2, &self.zeros, [nx, ny + 1, nz], [0.5, 0.0, 0.5]);
        re!(w, w2, &self.zeros, [nx, ny, nz + 1], [0.5, 0.5, 0.0]);
        re!(th, sc, &self.th0, [nx, ny, nz], [0.5, 0.5, 0.5]);
        re!(qv, sc, &self.qv0, [nx, ny, nz], [0.5, 0.5, 0.5]);
        re!(qc, sc, &self.zeros, [nx, ny, nz], [0.5, 0.5, 0.5]);
        re!(sm, sc, &self.zeros, [nx, ny, nz], [0.5, 0.5, 0.5]);
        re!(du, sc, &self.zeros, [nx, ny, nz], [0.5, 0.5, 0.5]);
        {
            // (the dust the blast has raised beyond the old grid's edge)
            let (h, r0, r1, dense, far, amount) = (self.h, 0.245 * nxu as f32 * self.h, self.front_at, self.dust_dense, self.dust_max, 3.5e-3f32);
            launch!(s, &self.k.blast_dust, cfg3(self.n), &mut self.du, &nx, &ny, &nz, &h, &r0, &r1, &dense, &far, &amount)?;
        }
        self.regrids += 1;
        // (the coarsened flow is no longer quite divergence free)
        self.pressure(4)
    }

    /// The state the renderer draws (nuke_sim.cu `pack`).
    pub fn frame(&mut self) -> Result<Frame> {
        let (nx, ny, nz) = (self.n[0] as i32, self.n[1] as i32, self.n[2] as i32);
        let s = self.stream.clone();
        launch!(s, &self.k.pack, cfg3(self.n), &mut self.out, &self.sm, &self.du, &self.qc, &self.th, &self.pi0, &self.levels[0].rho0, &nx, &ny, &nz)?;
        let words = cuda(s.clone_dtoh(&self.out))?;
        let data = bytemuck::cast_slice(&words).to_vec();
        let light = self.light()?;
        Ok(Frame { n: self.n, h: self.h, time: self.time as f32, top: self.top, reach: self.reach, data, light })
    }

    /// The cloud's own shadow (nuke_sim.cu `sun_slice`, `column_depth`): per cell how much of it
    /// lies towards the sun (`self.sun`: east, north, up), above and below, as the renderer
    /// reads it: three bytes exp(-tau / 4) and a spare.
    fn light(&mut self) -> Result<Vec<u8>> {
        let s = self.stream.clone();
        let n = self.n;
        let (nx, ny, nz, h) = (n[0] as i32, n[1] as i32, n[2] as i32, self.h);
        // (the mixing's and the advection's scratch arrays are free between steps)
        launch!(s, &self.k.extinction, cfg3(n), &mut self.kt, &self.sm, &self.du, &self.qc, &self.th, &self.pi0, &self.levels[0].rho0, &nx, &ny, &nz)?;
        let l = self.sun;
        let axis = (0..3).max_by(|a, b| l[*a].abs().partial_cmp(&l[*b].abs()).unwrap()).unwrap();
        let (ia, ib) = ((axis + 1) % 3, (axis + 2) % 3);
        let (la, lb, len) = (l[ia] / l[axis].abs(), l[ib] / l[axis].abs(), h / l[axis].abs());
        let axis_i = axis as i32;
        for step in 0..n[axis] {
            // from the face the sun shines on, inwards
            let (slice, prev) = if l[axis] > 0.0 { ((n[axis] - 1 - step) as i32, if step == 0 { -1 } else { (n[axis] - step) as i32 }) } else { (step as i32, step as i32 - 1) };
            launch!(s, &self.k.sun_slice, cfg2(n[ia], n[ib]), &mut self.fwd, &self.kt, &nx, &ny, &nz, &axis_i, &slice, &prev, &la, &lb, &len)?;
        }
        let (up, down) = (1i32, -1i32);
        launch!(s, &self.k.column_depth, cfg2(n[0], n[1]), &mut self.bck, &self.kt, &nx, &ny, &nz, &h, &up)?;
        launch!(s, &self.k.column_depth, cfg2(n[0], n[1]), &mut self.sc, &self.kt, &nx, &ny, &nz, &h, &down)?;
        // (and where the cloud is, widened by three cells: the renderer skips the air beyond)
        launch!(s, &self.k.occ_source, cfg3(n), &mut self.u2, &self.kt, &self.sm, &self.th, &self.pi0, &nx, &ny, &nz)?;
        let rad = 3i32;
        for axis in 0..3i32 {
            if axis % 2 == 0 {
                launch!(s, &self.k.dilate, cfg3(n), &mut self.w2, &self.u2, &nx, &ny, &nz, &axis, &rad)?;
            } else {
                launch!(s, &self.k.dilate, cfg3(n), &mut self.u2, &self.w2, &nx, &ny, &nz, &axis, &rad)?;
            }
        }
        launch!(s, &self.k.pack_light_occ, cfg3(n), &mut self.out, &self.fwd, &self.bck, &self.sc, &self.w2, &nx, &ny, &nz)?;
        let words = cuda(s.clone_dtoh(&self.out))?;
        Ok(bytemuck::cast_slice(&words).to_vec())
    }
}

/// `--nuke-dump dir[,kt[,hob[,seconds[,cells]]]]`: run the solver alone and write pictures of the
/// cloud, to judge the physics: left, a section through the axis (dust brown, cloud water white,
/// the fireball's residue red-brown, glowing where it is hot); right, the cloud seen from the
/// side (what a ray through it meets). A tick every kilometre up the left edge.
pub fn dump(arg: &str) -> Result<()> {
    let v: Vec<&str> = arg.split(',').collect();
    let dir = std::path::PathBuf::from(v[0]);
    let num = |k: usize, d: f32| v.get(k).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (kt, hob, seconds, cells) = (num(1, 100.0), num(2, 500.0), num(3, 600.0), num(4, 160.0) as usize);
    std::fs::create_dir_all(&dir)?;
    let m = super::nuke::Model::new(kt, hob);
    let start = m.start(300.0);
    let n = [cells, cells, cells];
    let t0 = std::time::Instant::now();
    let mut sim = Sim::new(start, n)?;
    {
        let (m2, off) = (m.clone(), m.handover());
        sim.front = Some(Box::new(move |t: f32| {
            let f = m2.front(t + off);
            (f * f - m2.hob * m2.hob).max(0.0).sqrt()
        }));
    }
    println!("Nuke solver: {kt} kt at {hob} m, bubble {:.0} m at {:.0} K, grid {}x{}x{} of {:.1} m cells, CUDA ready in {:.2}s", start.radius, start.temp, n[0], n[1], n[2], sim.h, t0.elapsed().as_secs_f32());
    let times = [0.0f32, 4.0, 10.0, 20.0, 30.0, 60.0, 120.0, 240.0, 420.0, 600.0];
    let mut next = 0;
    let t1 = std::time::Instant::now();
    loop {
        if next < times.len() && sim.time as f32 >= times[next].min(seconds) {
            let f = sim.frame()?;
            println!(
                "  t {:6.1} s  step {:5}  cells {:5.1} m  top {:5.2} km  reach {:5.2} km  fastest {:5.1} m/s  div {:.1e} /s  ({:.1} s of work)",
                sim.time, sim.steps, sim.h, sim.top / 1e3, sim.reach / 1e3, sim.vmax, sim.div, t1.elapsed().as_secs_f32()
            );
            let [nx, ny, nz] = f.n;
            let (wpx, hpx) = (2 * nx, nz);
            let mut img = vec![0u8; wpx * hpx * 3];
            let cell = |i: usize, j: usize, k: usize| -> [f32; 4] {
                let c = &f.data[4 * ((k * ny + j) * nx + i)..];
                let d = |b: u8| (b as f32 / 255.0).powi(2);
                [d(c[0]), d(c[1]) * 8e-3, d(c[2]) * 4e-3, 250.0 + d(c[3]) * 4000.0]
            };
            for y in 0..hpx {
                let k = nz - 1 - y;
                let sky = [0.36 - 0.2 * k as f32 / nz as f32, 0.52 - 0.25 * k as f32 / nz as f32, 0.78 - 0.25 * k as f32 / nz as f32];
                let mix = |a: &mut [f32; 3], b: [f32; 3], t: f32| (0..3).for_each(|q| a[q] += (b[q] - a[q]) * t);
                for x in 0..nx {
                    // the section through the axis
                    let c = cell(x, ny / 2, k);
                    let mut px = sky;
                    mix(&mut px, [0.45, 0.2, 0.15], (c[0] * 6.0).min(1.0) * 0.85);
                    mix(&mut px, [0.5, 0.4, 0.3], (c[1] / 1.5e-3).min(1.0));
                    mix(&mut px, [0.97, 0.97, 0.97], (c[2] / 4e-4).min(1.0) * 0.9);
                    let glow = ((c[3] - 900.0) / 2500.0).clamp(0.0, 1.0);
                    mix(&mut px, [1.0, 0.8 * glow + 0.2, glow * glow], glow);
                    if x < 8 && ((k as f32 * f.h) % 1000.0) < f.h {
                        px = [1.0, 1.0, 0.0];
                    }
                    // from the side: the depth of cloud a ray along y passes
                    let mut tau = 0.0;
                    let mut col = [0.0f32; 3];
                    let mut tr = 1.0f32;
                    for j in 0..ny {
                        let c = cell(x, j, k);
                        let ext = (0.035 * c[0] + 30.0 * c[1] + 150.0 * c[2]) * f.h;
                        let a = 1.0 - (-ext).exp();
                        let shade = [0.42 * 0.035 * c[0] + 0.62 * 30.0 * c[1] + 0.98 * 150.0 * c[2], 0.26 * 0.035 * c[0] + 0.52 * 30.0 * c[1] + 0.98 * 150.0 * c[2], 0.2 * 0.035 * c[0] + 0.42 * 30.0 * c[1] + 0.98 * 150.0 * c[2]];
                        let e = (0.035 * c[0] + 30.0 * c[1] + 150.0 * c[2]).max(1e-9);
                        for q in 0..3 {
                            col[q] += tr * a * shade[q] / e;
                        }
                        tr *= 1.0 - a;
                        tau += ext;
                    }
                    let _ = tau;
                    let side = [col[0] + tr * sky[0], col[1] + tr * sky[1], col[2] + tr * sky[2]];
                    for q in 0..3 {
                        img[(y * wpx + x) * 3 + q] = (px[q].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
                        img[(y * wpx + nx + x) * 3 + q] = (side[q].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
                    }
                }
            }
            let path = dir.join(format!("cloud_{:04}.png", times[next] as u32));
            let mut enc = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(&path)?), wpx as u32, hpx as u32);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header()?.write_image_data(&img)?;
            next += 1;
            if next >= times.len() || times[next] > seconds {
                break;
            }
        }
        sim.step()?;
    }
    Ok(())
}
