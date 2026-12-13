//! Quadrature rules.
//!
//! * Gauss-Hermite (physicists', weight exp(-x^2)) by Newton iteration on the
//!   orthonormal Hermite recurrence (Numerical Recipes `gauher`). Stored as
//!   nodes x_k and lwx_k = ln w_k + x_k^2, so that
//!       INT f(u) du ~= c sqrt(2) SUM_k exp(lwx_k) f(m + c sqrt(2) x_k)
//!   for any centre m and scale c. With c the conditional SD at the mode this
//!   is the rule rbloo uses (.gh_rule with u = mode + sd * z, z = sqrt(2) x).
//! * Adaptive Gauss-Kronrod (G7/K15, QUADPACK qk15 constants) with recursive
//!   bisection, for integrals with breakpoints (exceedance probabilities).

pub struct GhRule {
    pub x: Vec<f64>,
    pub lwx: Vec<f64>,
}

impl GhRule {
    pub fn new(n: usize) -> GhRule {
        let (x, w) = gauher(n);
        let lwx = x.iter().zip(w.iter()).map(|(xi, wi)| wi.ln() + xi * xi).collect();
        GhRule { x, lwx }
    }
}

/// Physicists' Gauss-Hermite nodes and weights, n >= 1.
pub fn gauher(n: usize) -> (Vec<f64>, Vec<f64>) {
    const EPS: f64 = 3.0e-14;
    const PIM4: f64 = 0.751_125_544_464_942_5; // pi^(-1/4)
    let mut x = vec![0.0; n];
    let mut w = vec![0.0; n];
    let m = (n + 1) / 2;
    let nf = n as f64;
    let mut z = 0.0;
    for i in 1..=m {
        z = match i {
            1 => (2.0 * nf + 1.0).sqrt() - 1.855_75 * (2.0 * nf + 1.0).powf(-0.166_67),
            2 => z - 1.14 * nf.powf(0.426) / z,
            3 => 1.86 * z - 0.86 * x[0],
            4 => 1.91 * z - 0.91 * x[1],
            _ => 2.0 * z - x[i - 3],
        };
        let mut pp = 0.0;
        for _ in 0..100 {
            let mut p1 = PIM4;
            let mut p2 = 0.0;
            for j in 1..=n {
                let p3 = p2;
                p2 = p1;
                let jf = j as f64;
                p1 = z * (2.0 / jf).sqrt() * p2 - ((jf - 1.0) / jf).sqrt() * p3;
            }
            pp = (2.0 * nf).sqrt() * p2;
            let z1 = z;
            z = z1 - p1 / pp;
            if (z - z1).abs() <= EPS {
                break;
            }
        }
        x[i - 1] = z;
        x[n - i] = -z;
        w[i - 1] = 2.0 / (pp * pp);
        w[n - i] = w[i - 1];
    }
    if n % 2 == 1 {
        x[m - 1] = 0.0; // exact centre node
    }
    // ascending order
    x.reverse();
    w.reverse();
    (x, w)
}

const XGK: [f64; 8] = [
    0.991_455_371_120_812_639_206_854_697_526_329,
    0.949_107_912_342_758_524_526_189_684_047_851,
    0.864_864_423_359_769_072_789_712_788_640_926,
    0.741_531_185_599_394_439_863_864_773_280_788,
    0.586_087_235_467_691_130_294_144_845_693_013,
    0.405_845_151_377_397_166_906_606_412_076_961,
    0.207_784_955_007_898_467_600_689_403_773_245,
    0.0,
];
const WGK: [f64; 8] = [
    0.022_935_322_010_529_224_963_732_008_058_970,
    0.063_092_092_629_978_553_290_700_663_189_204,
    0.104_790_010_322_250_183_839_876_322_541_518,
    0.140_653_259_715_525_918_745_189_590_510_238,
    0.169_004_726_639_267_902_826_583_426_598_550,
    0.190_350_578_064_785_409_913_256_402_421_014,
    0.204_432_940_075_298_892_414_161_999_234_649,
    0.209_482_141_084_727_828_012_999_174_891_714,
];
// Gauss weights for the K15 nodes with odd index (1, 3, 5, 7).
const WG: [f64; 4] = [
    0.129_484_966_168_869_693_270_611_432_679_082,
    0.279_705_391_489_276_667_901_467_771_423_780,
    0.381_830_050_505_118_944_950_369_775_488_975,
    0.417_959_183_673_469_387_755_102_040_816_327,
];

/// One G7/K15 pass for a vector-valued integrand: (Kronrod, |Kronrod - Gauss|).
fn gk15_3<F: FnMut(f64) -> [f64; 3]>(f: &mut F, a: f64, b: f64) -> ([f64; 3], [f64; 3]) {
    let c = 0.5 * (a + b);
    let h = 0.5 * (b - a);
    let fc = f(c);
    let mut rk = [0.0; 3];
    let mut rg = [0.0; 3];
    for t in 0..3 {
        rk[t] = fc[t] * WGK[7];
        rg[t] = fc[t] * WG[3];
    }
    for j in 0..7 {
        let dx = h * XGK[j];
        let (l, r) = (f(c - dx), f(c + dx));
        for t in 0..3 {
            let s = l[t] + r[t];
            rk[t] += WGK[j] * s;
            if j % 2 == 1 {
                rg[t] += WG[j / 2] * s;
            }
        }
    }
    let mut k = [0.0; 3];
    let mut e = [0.0; 3];
    for t in 0..3 {
        k[t] = rk[t] * h;
        e[t] = ((rk[t] - rg[t]) * h).abs();
    }
    (k, e)
}

/// Adaptive G7/K15 for a vector-valued integrand: bisect until every
/// component's error estimate is within its tolerance (or depth 30).
pub fn gk_adapt3<F: FnMut(f64) -> [f64; 3]>(f: &mut F, a: f64, b: f64, tol: &[f64; 3], depth: u32) -> [f64; 3] {
    if b <= a {
        return [0.0; 3];
    }
    let (k, err) = gk15_3(f, a, b);
    if (err[0] <= tol[0] && err[1] <= tol[1] && err[2] <= tol[2]) || depth >= 30 {
        return k;
    }
    let mid = 0.5 * (a + b);
    let half = [tol[0] * 0.5, tol[1] * 0.5, tol[2] * 0.5];
    let l = gk_adapt3(f, a, mid, &half, depth + 1);
    let r = gk_adapt3(f, mid, b, &half, depth + 1);
    [l[0] + r[0], l[1] + r[1], l[2] + r[2]]
}

pub fn logsumexp(v: &[f64]) -> f64 {
    let mx = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !mx.is_finite() {
        return mx;
    }
    mx + v.iter().map(|x| (x - mx).exp()).sum::<f64>().ln()
}
