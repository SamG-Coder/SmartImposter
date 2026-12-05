//! Snow on the globe: where it lies, from a climate (latitude, longitude, altitude, the time of
//! year). The ground shader has the same numbers (shaders/snow.glsl climateTemp / snowCover) and
//! lays the snow; here the trees ask, so that the conifers of a snowed-in forest are the
//! snow-laden forks of their species (tools/snow_trees.py) and its broadleaves stand bare.
//!
//! `SI_SNOW=off`: no snow but the land cover's own ice.

use std::sync::atomic::{AtomicU32, Ordering};

/// The time of year the run started in, as f32 bits (NaN: no snow).
static SEASON: AtomicU32 = AtomicU32::new(0x7FC0_0000);

/// The time of year at a UTC time (seconds since 1970): 1 in the middle of the northern winter
/// (20 January: the cold lags the sun by a month), -1 in the middle of its summer.
pub fn winter_north(unix: f64) -> f32 {
    let day = (unix / 86_400.0).rem_euclid(365.2425);
    ((day - 19.0) / 365.2425 * std::f64::consts::TAU).cos() as f32
}

pub fn enabled() -> bool {
    std::env::var("SI_SNOW").map(|v| v != "off").unwrap_or(true)
}

/// Set the season the trees grow in (the start of the run).
pub fn set_season(unix: f64) {
    if enabled() {
        SEASON.store(winter_north(unix).to_bits(), Ordering::Relaxed);
    }
}

/// The season the trees grow in; None: no snow.
pub fn season() -> Option<f32> {
    let w = f32::from_bits(SEASON.load(Ordering::Relaxed));
    (!w.is_nan()).then_some(w)
}

fn blob(lat: f32, lon: f32, clat: f32, clon: f32, rlat: f32, rlon: f32) -> f32 {
    let mut dl = lon - clon;
    dl -= 360.0 * (dl / 360.0 + 0.5).floor();
    let (a, b) = ((lat - clat) / rlat, dl / rlon);
    (-(a * a + b * b)).exp()
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Mean air temperature (C) now and in the warmest month (snow.glsl climateTemp).
pub fn temperature(lat: f64, lon: f64, elev: f32, winter_n: f32) -> (f32, f32) {
    let (lat, lon) = (lat as f32, lon as f32);
    let sl = lat.to_radians().sin().abs();
    let hemi = (lat / 8.0).clamp(-1.0, 1.0);
    let winter = winter_n * hemi;
    let depth = (2.0 + 14.0 * sl.powf(1.2)) * (0.55 + 0.45 * (hemi * 0.5 + 0.5));
    let europe = blob(lat, lon, 55.0, 5.0, 16.0, 35.0);
    let pacific = blob(lat, lon, 50.0, -127.0, 12.0, 8.0);
    let ann = 27.0 - 40.0 * sl.powf(2.2)
        + 7.0 * europe
        + 12.0 * blob(lat, lon, 33.0, 88.0, 7.0, 16.0)
        + 8.0 * blob(lat, lon, 40.0, -110.0, 9.0, 9.0)
        + 9.0 * blob(lat, lon, -19.0, -67.5, 8.0, 5.0);
    let dev = 9.0 * blob(lat, lon, 54.0, -2.0, 12.0, 16.0) + 16.0 * pacific
        - 8.0 * blob(lat, lon, 50.0, -98.0, 14.0, 26.0)
        - 10.0 * blob(lat, lon, 62.0, 110.0, 14.0, 40.0);
    // the northern lands' summer (snow.glsl climateTemp): warmer than the zonal mean
    let land = 7.0 * smoothstep(48.0, 58.0, lat) * (1.0 - smoothstep(66.0, 74.0, lat)) * (1.0 - europe - pacific).max(0.0);
    let lapse = (0.0056 + 0.0009 * smoothstep(0.2, 0.6, sl)) * elev.max(0.0);
    (ann - depth * winter + dev * winter.max(0.0) + land * (-winter).max(0.0) - lapse, ann + depth + land - lapse)
}

/// How much of the ground lies under snow, 0..1 (snow.glsl snowCover).
pub fn cover(lat: f64, lon: f64, elev: f32, winter_n: f32) -> f32 {
    let (now, warmest) = temperature(lat, lon, elev, winter_n);
    smoothstep(1.5, -2.5, now).max(smoothstep(5.5, 2.0, warmest))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn where_snow_lies() {
        let jan = winter_north(crate::globe::sky::parse_utc("2026-01-20").unwrap());
        let jul = winter_north(crate::globe::sky::parse_utc("2026-07-20").unwrap());
        assert!(jan > 0.99 && jul < -0.99);
        // January: Moscow, Oslo, Minneapolis and an alp are white; Paris, London, Miami are not
        assert!(cover(55.7, 37.6, 150.0, jan) > 0.9);
        assert!(cover(59.9, 10.7, 50.0, jan) > 0.9);
        assert!(cover(45.0, -93.3, 250.0, jan) > 0.9);
        assert!(cover(46.5, 10.0, 1500.0, jan) > 0.9);
        assert!(cover(48.9, 2.3, 50.0, jan) < 0.05);
        assert!(cover(51.5, -0.1, 20.0, jan) < 0.05);
        assert!(cover(25.8, -80.2, 2.0, jan) == 0.0);
        // July: the taiga and the alpine valleys are clear, the high Alps and Greenland's ice are
        // not; Tibet's plateau is clear, the Australian Alps have their winter
        assert!(cover(62.0, 100.0, 300.0, jul) == 0.0);
        assert!(cover(46.5, 10.0, 1800.0, jul) == 0.0);
        assert!(cover(46.5, 10.0, 3300.0, jul) > 0.8);
        assert!(cover(39.0, -106.0, 3300.0, jul) == 0.0);
        assert!(cover(70.0, 100.0, 50.0, jul) == 0.0);
        assert!(cover(-3.07, 37.35, 5600.0, jul) > 0.9);
        assert!(cover(-3.07, 37.35, 3500.0, jul) == 0.0);
        assert!(cover(72.0, -40.0, 2500.0, jul) > 0.9);
        assert!(cover(33.0, 88.0, 4600.0, jul) < 0.05);
        assert!(cover(-36.5, 148.3, 1900.0, jul) > 0.8);
        assert!(cover(-37.8, 145.0, 30.0, jul) == 0.0);
        // The Arctic foothills of Alaska (Toolik, 720 m) are green tundra from June to September
        // and white in winter; the Brooks Range above them keeps its snow from about 2000 m
        let jun = winter_north(crate::globe::sky::parse_utc("2026-06-21").unwrap());
        assert!(cover(68.64, -149.57, 720.0, jun) == 0.0);
        assert!(cover(68.64, -149.57, 720.0, jul) == 0.0);
        assert!(cover(68.64, -149.57, 720.0, jan) > 0.99);
        assert!(cover(68.4, -149.5, 2000.0, jul) > 0.9);
        // the Siberian and Canadian tundra and taiga in July, Greenland's ice in June
        assert!(cover(69.3, 88.2, 60.0, jul) == 0.0);
        assert!(cover(68.3, -133.5, 70.0, jul) == 0.0);
        assert!(cover(72.0, -40.0, 2500.0, jun) > 0.9);
    }
}
