//! Compiles every ray tracing / compute shader in `shaders/` to SPIR-V with glslangValidator, and
//! (when DLSS_SDK points at the NVIDIA DLSS SDK) the DLSS Ray Reconstruction shim in `native/`.

use std::{env, path::PathBuf, process::Command};

fn main() {
    build_dlss();
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let glslang = env::var("VULKAN_SDK")
        .ok()
        .map(|s| PathBuf::from(s).join("Bin").join("glslangValidator.exe"))
        .filter(|p| p.exists())
        .unwrap_or_else(|| PathBuf::from("glslangValidator"));

    // The forest growth cache (world.rs grow_forest_cached) is only valid for the code that grew
    // it: a hash of the sources it lives in names the cache files.
    let mut code = 0xcbf2_9ce4_8422_2325u64;
    for f in ["src/world.rs", "src/biome.rs", "src/erosion.rs"] {
        println!("cargo:rerun-if-changed={f}");
        for b in std::fs::read(f).expect("world sources").iter().filter(|b| **b != 13) {
            code = (code ^ *b as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
    println!("cargo:rustc-env=SI_WORLD_CODE={code:016x}");
    println!("cargo:rerun-if-changed=shaders");
    for entry in std::fs::read_dir("shaders").expect("shaders dir") {
        let path = entry.unwrap().path();
        println!("cargo:rerun-if-changed={}", path.display());
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        if !matches!(ext, "rgen" | "rmiss" | "rchit" | "rint" | "rahit" | "comp") {
            continue;
        }
        let name = path.file_name().unwrap().to_str().unwrap();
        compile(&glslang, &path, &out.join(format!("{name}.spv")), &[]);
        if name == "main.rgen" {
            // Shader Execution Reordering variant (used when the device supports it).
            compile(&glslang, &path, &out.join("main_ser.rgen.spv"), &["-DSER"]);
        }
        // Profiling variants (SI_PROF_CLOCK, shaders/prof.glsl): the shader's own main renamed
        // and wrapped in one that counts its clock. Loaded only when asked for.
        const PROF: &[&str] = &["-DPROF", "-Dmain=userMain"];
        match name {
            "main.rgen" => {
                compile(&glslang, &path, &out.join("main_prof.rgen.spv"), PROF);
                compile(&glslang, &path, &out.join("main_ser_prof.rgen.spv"), &["-DSER", "-DPROF", "-Dmain=userMain"]);
                // Shader Execution Reordering with the pixel's place as a coherence hint
                compile(&glslang, &path, &out.join("main_ser_hint.rgen.spv"), &["-DSER", "-DSER_HINT"]);
            }
            "impostor.rint" => {
                compile(&glslang, &path, &out.join("impostor_prof.rint.spv"), PROF);
                // (the counting variant of the order-free march: hits counted whatever the order)
                compile(&glslang, &path, &out.join("impostor_prof_fullseg.rint.spv"), &["-DPROF", "-Dmain=userMain", "-DFULLSEG"]);
                // (diagnostic, SI_RINT_FULLSEG: impostor.rint's march independent of the order of the hits)
                compile(&glslang, &path, &out.join("impostor_fullseg.rint.spv"), &["-DFULLSEG"]);
                // (diagnostic references: the order-free march in 8 and 16 times the steps)
                compile(&glslang, &path, &out.join("impostor_ref8.rint.spv"), &["-DFULLSEG", "-DMARCH_SCALE=8"]);
                compile(&glslang, &path, &out.join("impostor_ref16.rint.spv"), &["-DFULLSEG", "-DMARCH_SCALE=16"]);
            }
            "tri.rahit" | "tri.rchit" | "globe.rchit" | "impostor.rchit" => {
                let (stem, ext) = name.split_once('.').unwrap();
                compile(&glslang, &path, &out.join(format!("{stem}_prof.{ext}.spv")), PROF);
            }
            _ => {}
        }
    }
}

fn compile(glslang: &PathBuf, src: &PathBuf, dst: &PathBuf, defines: &[&str]) {
    let result = Command::new(glslang)
        .args(["--target-env", "vulkan1.3", "-V", "-Ishaders"])
        .args(defines)
        .arg(src)
        .arg("-o")
        .arg(dst)
        .output()
        .expect("failed to run glslangValidator (is the Vulkan SDK installed?)");
    if !result.status.success() {
        panic!(
            "shader {} failed to compile:\n{}{}",
            src.display(),
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
    }
}

/// DLSS Ray Reconstruction is optional: with DLSS_SDK set to the SDK root (include/, lib/), the
/// C++ shim is compiled and linked against NGX and the `dlss` cfg is enabled. The SDK is NVIDIA's
/// and is not part of this repository.
fn build_dlss() {
    println!("cargo:rustc-check-cfg=cfg(dlss)");
    println!("cargo:rerun-if-env-changed=DLSS_SDK");
    println!("cargo:rerun-if-changed=native/dlss_shim.cpp");
    let Some(sdk) = env::var("DLSS_SDK").ok().map(PathBuf::from).filter(|p| p.join("include").join("nvsdk_ngx_vk.h").exists()) else {
        println!("cargo:warning=DLSS_SDK not set (or not the DLSS SDK root): building without DLSS Ray Reconstruction");
        return;
    };
    let vk_include = env::var("VULKAN_SDK").map(|s| PathBuf::from(s).join("Include")).expect("VULKAN_SDK is needed for the DLSS shim");
    cc::Build::new()
        .cpp(true)
        .file("native/dlss_shim.cpp")
        .include(sdk.join("include"))
        .include(vk_include)
        .flag_if_supported("/std:c++17")
        .warnings(false)
        .compile("si_dlss_shim");
    // nvsdk_ngx_d: NGX static library for the dynamic CRT (Rust's default on MSVC).
    println!("cargo:rustc-link-search=native={}", sdk.join("lib").join("Windows_x86_64").join("x64").display());
    println!("cargo:rustc-link-lib=static=nvsdk_ngx_d");
    println!("cargo:rustc-cfg=dlss");
}
