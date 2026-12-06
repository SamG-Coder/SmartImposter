//! `--path file --shot folder`: scripted camera paths, recorded frame by frame for explainer
//! clips. A file holds one or more clips (`clip <name>` starts one); they are recorded one after
//! the other in one run. Every frame steps a fixed 1/60 s along the clip's path and every
//! `--path-every`th frame is saved as `<folder>/<name>/00000.png`, `00001.png`, ...; the run exits
//! after the last clip.
//! Before the first saved frame the camera holds at the first key (`--path-warm` frames, default
//! 90) so the denoiser has its history; on the globe a frame is only saved once the view has
//! streamed in (the path waits, so the pictures are complete and the motion stays even).
//!
//! File format (`#` starts a comment), one key per line:
//!
//! ```text
//! clip orbit
//! <seconds> a,b,c,yaw,pitch [lod=<m>] [debug=<n>]
//! ```
//!
//! Forest scenes: a, b, c = x, height above the ground, z (as `--views`). The globe: a, b, c =
//! lat, lon, height above the ground (heights are blended on a log scale, so a climb from the
//! treetops to orbit is even). Yaw / heading and pitch in degrees, unwrapped (write 370, not 10,
//! to keep turning the same way). `lod`: the mesh distance (blended); `debug`: the debug view from
//! this key on. Between keys the camera follows a smooth Hermite spline in time, easing in and
//! out at the first and last keys.

use anyhow::{bail, Context, Result};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Key {
    pub t: f64,
    pub p: [f64; 5],
    pub lod: Option<f64>,
    pub debug: Option<u32>,
}

/// Where the camera is at one time on the path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub p: [f64; 5],
    pub lod: Option<f32>,
    pub debug: Option<u32>,
}

pub struct CamPath {
    pub name: String,
    pub keys: Vec<Key>,
    /// globe: the third coordinate is a height, blended on a log scale
    pub log_height: bool,
}

/// The clips of a path file (a file without `clip` lines is one clip named "path").
pub fn parse(text: &str, log_height: bool) -> Result<Vec<CamPath>> {
    let mut clips: Vec<CamPath> = Vec::new();
    let mut keys: Vec<Key> = Vec::new();
    let mut name = String::from("path");
    let close = |name: &str, keys: &mut Vec<Key>, clips: &mut Vec<CamPath>| -> Result<()> {
        if !keys.is_empty() {
            clips.push(CamPath { name: name.to_string(), keys: std::mem::take(keys), log_height });
        }
        Ok(())
    };
    for (n, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if let Some(c) = line.strip_prefix("clip ") {
            close(&name, &mut keys, &mut clips)?;
            name = c.trim().to_string();
            continue;
        }
        let mut it = line.split_whitespace();
        let t: f64 = it.next().unwrap_or("").parse().with_context(|| format!("path line {}: time", n + 1))?;
        let v: Vec<f64> = it.next().unwrap_or("").split(',').filter_map(|x| x.trim().parse().ok()).collect();
        if v.len() != 5 {
            bail!("path line {}: want a,b,c,yaw,pitch", n + 1);
        }
        let mut k = Key { t, p: [v[0], v[1], v[2], v[3], v[4]], lod: None, debug: None };
        for opt in it {
            match opt.split_once('=') {
                Some(("lod", x)) => k.lod = x.parse().ok(),
                Some(("debug", x)) => k.debug = x.parse().ok(),
                _ => bail!("path line {}: unknown option {opt}", n + 1),
            }
        }
        if let Some(prev) = keys.last() {
            if k.t <= prev.t {
                bail!("path line {}: times must increase", n + 1);
            }
        }
        keys.push(k);
    }
    close(&name, &mut keys, &mut clips)?;
    if clips.is_empty() {
        bail!("the path has no keys");
    }
    Ok(clips)
}

pub fn load(path: &str, log_height: bool) -> Result<Vec<CamPath>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading path {path}"))?;
    parse(&text, log_height)
}

impl CamPath {
    pub fn duration(&self) -> f64 {
        self.keys.last().unwrap().t - self.keys[0].t
    }

    /// The pose `t` seconds after the first key (clamped to the path).
    pub fn at(&self, t: f64) -> Pose {
        let k = &self.keys;
        let t = (k[0].t + t).clamp(k[0].t, k[k.len() - 1].t);
        let i = k.partition_point(|x| x.t <= t).clamp(1, k.len().max(2) - 1).min(k.len() - 1);
        if k.len() == 1 {
            return Pose { p: k[0].p, lod: k[0].lod.map(|x| x as f32), debug: k[0].debug };
        }
        let (a, b) = (i - 1, i);
        let h = k[b].t - k[a].t;
        let s = (t - k[a].t) / h;
        // (the value blended: a globe height on a log scale)
        let val = |j: usize, c: usize| if self.log_height && c == 2 { k[j].p[c].max(0.01).ln() } else { k[j].p[c] };
        // Hermite tangents (per second): central differences, zero at the ends (ease in, out)
        let tan = |j: usize, c: usize| {
            if j == 0 || j + 1 == k.len() {
                0.0
            } else {
                (val(j + 1, c) - val(j - 1, c)) / (k[j + 1].t - k[j - 1].t)
            }
        };
        let (s2, s3) = (s * s, s * s * s);
        let (h00, h10, h01, h11) = (2.0 * s3 - 3.0 * s2 + 1.0, s3 - 2.0 * s2 + s, -2.0 * s3 + 3.0 * s2, s3 - s2);
        let mut p = [0.0; 5];
        for (c, out) in p.iter_mut().enumerate() {
            let v = h00 * val(a, c) + h10 * h * tan(a, c) + h01 * val(b, c) + h11 * h * tan(b, c);
            *out = if self.log_height && c == 2 { v.exp() } else { v };
        }
        // the mesh distance: smooth between the keys that give one; the debug view: the last given
        let lods: Vec<(f64, f64)> = k.iter().filter_map(|x| x.lod.map(|l| (x.t, l))).collect();
        let lod = match lods.partition_point(|x| x.0 <= t) {
            _ if lods.is_empty() => None,
            0 => Some(lods[0].1),
            j if j == lods.len() => Some(lods[j - 1].1),
            j => {
                let (l0, l1) = (lods[j - 1], lods[j]);
                let u = ((t - l0.0) / (l1.0 - l0.0)).clamp(0.0, 1.0);
                Some(l0.1 + (l1.1 - l0.1) * u * u * (3.0 - 2.0 * u))
            }
        };
        let debug = k.iter().take_while(|x| x.t <= t).filter_map(|x| x.debug).last();
        Pose { p, lod: lod.map(|x| x as f32), debug }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_through_keys_and_eases() {
        let p = parse("0 0,2,0,0,0 lod=50 debug=1\n2 10,2,0,90,0\n4 20,2,0,180,0 lod=10 debug=0", false).unwrap().remove(0);
        assert_eq!(p.duration(), 4.0);
        let a = p.at(0.0);
        assert_eq!(a.p, [0.0, 2.0, 0.0, 0.0, 0.0]);
        assert_eq!(a.debug, Some(1));
        let m = p.at(2.0);
        assert!((m.p[0] - 10.0).abs() < 1e-9 && (m.p[3] - 90.0).abs() < 1e-9);
        assert_eq!(p.at(3.9).debug, Some(1));
        assert_eq!(p.at(4.0).debug, Some(0));
        assert_eq!(p.at(4.0).lod, Some(10.0));
        assert!((p.at(2.0).lod.unwrap() - 30.0).abs() < 1e-4);
        // eases in: the first step is far shorter than the average speed's
        assert!(p.at(1.0 / 60.0).p[0] < 0.05);
        // monotone along a straight run
        let mut last = -1.0;
        for i in 0..=240 {
            let x = p.at(i as f64 / 60.0).p[0];
            assert!(x >= last - 1e-9);
            last = x;
        }
    }

    #[test]
    fn clips_split() {
        let c = parse("clip a\n0 0,1,0,0,0\n1 1,1,0,0,0\nclip b # two\n0 5,1,0,0,0", false).unwrap();
        assert_eq!(c.len(), 2);
        assert_eq!((c[0].name.as_str(), c[0].keys.len()), ("a", 2));
        assert_eq!((c[1].name.as_str(), c[1].duration()), ("b", 0.0));
    }

    #[test]
    fn log_height_climbs_evenly() {
        let p = parse("0 45,9,10,0,0\n10 45,9,1000000,0,-90", true).unwrap().remove(0);
        let h = p.at(5.0).p[2];
        assert!((h - 1e7f64.sqrt()).abs() < 1.0, "{h}"); // (the geometric mean, halfway)
    }
}
