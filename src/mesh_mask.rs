//! The impostor boxes of plants their mesh draws.
//!
//! Near the camera a plant is drawn as its mesh. Its impostor stays in its cluster's BLAS (one
//! box per plant: the cluster is a forest scene cell or a globe tree tile), and impostor.rint,
//! which the hardware runs for every box a ray stops at, returns at once for it: the first thing
//! it does is read the plant's state and leave when bit 2 says the mesh draws it. That holds for
//! every ray, primary, shadow, AO or reflection alike: the state is one value per plant and
//! frame. So such a box can never give a hit, and the ray tracing hardware only does work for it.
//!
//! A cluster that holds such plants is drawn from its twin instead: the same boxes in the same
//! order (the same primitive ids, so the same plant records), built once to be refitted, with the
//! boxes of the plants whose state has bit 2 folded to a point (mask.comp, from the plant state
//! buffer the frame's rays read). The twin is refitted only in a frame where that set of plants
//! has changed. A ray that passes through such a point anyway runs impostor.rint, which returns,
//! as before: what the rays find is the same either way.

use crate::accel::{self, Accel};
use crate::gpu::{align_up, Buffer, Gpu};
use anyhow::Result;
use ash::vk;
use gpu_allocator::MemoryLocation;
use std::collections::HashMap;

/// A cluster that may hold plants their mesh draws: its first plant record, its plant count,
/// the address of its own BLAS, and a number no other cluster has had (its BLAS's address may be
/// given to another cluster once it is freed).
#[derive(Clone, Copy)]
pub struct Cluster {
    pub first: u32,
    pub count: u32,
    pub addr: u64,
    pub serial: u64,
}

struct Twin {
    accel: Accel,
    /// the cluster's boxes as built (host-visible: written once) and as folded this frame
    src: Buffer,
    masked: Buffer,
    scratch: Buffer,
    first: u32,
    count: u32,
    /// which plants were folded when it was last refitted (a sum of their hashes, and how many)
    applied: (u64, u32),
    built: bool,
    last_used: u64,
}

#[derive(Default, Clone, Copy)]
pub struct MaskStats {
    pub twins: usize,
    pub built: usize,
    pub refits: usize,
    pub folded: usize,
    pub cpu_ms: f64,
    /// the slowest single frame's CPU time here, and the most twins built in one frame
    pub cpu_max: f64,
    pub built_max: usize,
}

pub struct MeshMask {
    on: bool,
    pipe: vk::Pipeline,
    layout: vk::PipelineLayout,
    twins: HashMap<u64, Twin>,
    /// this frame's work: (serial, build first)
    jobs: Vec<(u64, bool)>,
    frame: u64,
    pub stats: MaskStats,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Push {
    state: u64,
    src: u64,
    dst: u64,
    first: u32,
    count: u32,
}

/// Frames a twin is kept after its cluster last held a plant drawn as a mesh (the camera may
/// turn back).
const KEEP_FRAMES: u64 = 240;

fn mix(r: u32) -> u64 {
    // splitmix64
    let mut z = (r as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl MeshMask {
    pub fn new(gpu: &Gpu, spv: &[u8]) -> Result<Self> {
        // SI_MESH_MASK=0: every cluster drawn from its own BLAS (as before)
        let on = std::env::var("SI_MESH_MASK").map(|v| v != "0").unwrap_or(true);
        let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(std::mem::size_of::<Push>() as u32)];
        let layout = unsafe { gpu.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None)? };
        let m = gpu.shader_module(spv)?;
        let pipe = unsafe {
            gpu.device
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main"))
                        .layout(layout)],
                    None,
                )
                .map_err(|(_, e)| e)?[0]
        };
        unsafe { gpu.device.destroy_shader_module(m, None) };
        Ok(MeshMask { on, pipe, layout, twins: HashMap::new(), jobs: Vec::new(), frame: 0, stats: MaskStats::default() })
    }

    pub fn set_on(&mut self, on: bool) {
        self.on = on;
    }

    /// After the previous frame's fence, with this frame's instances and plant states final:
    /// point each impostor cluster that holds plants drawn as meshes at its twin (made now if it
    /// has none, refitted this frame where its set of such plants changed), and every other
    /// cluster at its own BLAS. `clusters` sorted by first record; `mesh`: the records whose
    /// state has bit 2 this frame; `boxes`: a cluster's boxes, its records in order.
    pub fn apply(
        &mut self,
        gpu: &Gpu,
        insts: &mut [vk::AccelerationStructureInstanceKHR],
        clusters: &[Cluster],
        mesh: impl Iterator<Item = u32>,
        mut boxes: impl FnMut(&Cluster) -> Vec<[f32; 6]>,
    ) -> Result<()> {
        if !self.on {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        self.frame += 1;
        let frame = self.frame;
        // the clusters in this frame's instance list (an instance may already point at a twin)
        let twin_of: HashMap<u64, u64> = self.twins.iter().map(|(s, t)| (t.accel.addr, *s)).collect();
        let by_addr: HashMap<u64, usize> = clusters.iter().enumerate().map(|(k, c)| (c.addr, k)).collect();
        let by_serial: HashMap<u64, usize> = clusters.iter().enumerate().map(|(k, c)| (c.serial, k)).collect();
        let mut at: Vec<(usize, usize)> = Vec::new(); // (instance, cluster)
        for (i, inst) in insts.iter().enumerate() {
            if inst.instance_shader_binding_table_record_offset_and_flags.low_24() != 1 {
                continue;
            }
            let a = unsafe { inst.acceleration_structure_reference.device_handle };
            let k = by_addr.get(&a).copied().or_else(|| twin_of.get(&a).and_then(|s| by_serial.get(s).copied()));
            if let Some(k) = k {
                at.push((i, k));
            }
        }
        let mut drawn = vec![false; clusters.len()];
        for &(_, k) in &at {
            drawn[k] = true;
        }
        // which plants of each drawn cluster their mesh draws
        let mut sig = vec![(0u64, 0u32); clusters.len()];
        let mut folded = 0;
        for r in mesh {
            let k = clusters.partition_point(|c| c.first <= r);
            if k == 0 {
                continue;
            }
            let c = &clusters[k - 1];
            if r < c.first + c.count && drawn[k - 1] {
                sig[k - 1].0 = sig[k - 1].0.wrapping_add(mix(r));
                sig[k - 1].1 += 1;
                folded += 1;
            }
        }
        let (mut built, mut refits) = (0, 0);
        for &(i, k) in &at {
            let c = &clusters[k];
            let mut addr = c.addr;
            if sig[k].1 > 0 {
                if !self.twins.contains_key(&c.serial) {
                    let b = boxes(c);
                    debug_assert_eq!(b.len(), c.count as usize);
                    let bytes: &[u8] = bytemuck::cast_slice(&b);
                    let mut src = gpu.create_buffer(bytes.len() as u64, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR, MemoryLocation::CpuToGpu, "twin boxes")?;
                    src.mapped()[..bytes.len()].copy_from_slice(bytes);
                    let masked = gpu.create_buffer(bytes.len() as u64, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR, MemoryLocation::GpuOnly, "twin folded boxes")?;
                    let (size, bs, us) = accel::twin_sizes(gpu, c.count);
                    let align = gpu.rt.scratch_alignment.max(256);
                    let scratch = gpu.create_buffer(bs.max(us) + align, vk::BufferUsageFlags::STORAGE_BUFFER, MemoryLocation::GpuOnly, "twin scratch")?;
                    let accel = accel::create_accel(gpu, vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL, size)?;
                    self.twins.insert(c.serial, Twin { accel, src, masked, scratch, first: c.first, count: c.count, applied: (0, u32::MAX), built: false, last_used: frame });
                }
                let t = self.twins.get_mut(&c.serial).unwrap();
                t.last_used = frame;
                if t.applied != sig[k] {
                    self.jobs.push((c.serial, !t.built));
                    built += !t.built as usize;
                    refits += 1;
                    t.applied = sig[k];
                    t.built = true;
                }
                addr = t.accel.addr;
            }
            insts[i].acceleration_structure_reference = vk::AccelerationStructureReferenceKHR { device_handle: addr };
        }
        // twins whose cluster has held no plant drawn as a mesh for a while, or is gone (no
        // instance of this frame points at them; the previous frame's is done: after its fence)
        let old: Vec<u64> = self.twins.iter().filter(|(_, t)| t.last_used + KEEP_FRAMES < frame).map(|(s, _)| *s).collect();
        for s in old {
            if let Some(mut t) = self.twins.remove(&s) {
                accel::destroy_accel(gpu, &mut t.accel);
                gpu.destroy_buffer(&mut t.src);
                gpu.destroy_buffer(&mut t.masked);
                gpu.destroy_buffer(&mut t.scratch);
            }
        }
        self.stats.twins = self.twins.len();
        self.stats.built += built;
        self.stats.refits += refits;
        self.stats.folded = folded;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        self.stats.cpu_ms += ms;
        self.stats.cpu_max = self.stats.cpu_max.max(ms);
        self.stats.built_max = self.stats.built_max.max(built);
        Ok(())
    }

    /// This frame's folds and refits, before the TLAS build. `state`: the plant state buffer's
    /// address (written by the host for this frame).
    pub fn record(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, state: u64) {
        if self.jobs.is_empty() {
            return;
        }
        let d = &gpu.device;
        let align = gpu.rt.scratch_alignment.max(256);
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipe);
            for (s, _) in &self.jobs {
                let t = &self.twins[s];
                let p = Push { state, src: t.src.addr, dst: t.masked.addr, first: t.first, count: t.count };
                d.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&p));
                d.cmd_dispatch(cb, t.count.div_ceil(64), 1, 1);
            }
        }
        gpu.memory_barrier(
            cb,
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::HOST_WRITE,
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR,
        );
        // a new twin: built from its boxes as they are (the structure's shape is that of all its
        // plants), then refitted with this frame's folds like the others
        let mut any_build = false;
        for (s, build) in &self.jobs {
            if *build {
                let t = &self.twins[s];
                accel::cmd_build_twin(gpu, cb, t.src.addr, t.count, t.accel.raw, align_up(t.scratch.addr, align), false);
                any_build = true;
            }
        }
        if any_build {
            gpu.memory_barrier(
                cb,
                vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
                vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
            );
        }
        // (SI_MASK_NOFOLD, diagnostic: the twins refitted from their boxes unfolded, the same boxes
        // as their clusters' own: only the structure differs)
        let nofold = std::env::var("SI_MASK_NOFOLD").is_ok();
        for (s, _) in std::mem::take(&mut self.jobs) {
            let t = &self.twins[&s];
            accel::cmd_build_twin(gpu, cb, if nofold { t.src.addr } else { t.masked.addr }, t.count, t.accel.raw, align_up(t.scratch.addr, align), true);
        }
        gpu.memory_barrier(
            cb,
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
            vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR | vk::PipelineStageFlags2::RAY_TRACING_SHADER_KHR,
            vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR,
        );
    }
}
