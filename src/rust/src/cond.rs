//! The conditional of one group's random intercept given a base draw:
//!
//!   f(a) = SUM_i [ll(y_i, a + o_i) + cst_i] + log N(a | mu, sigma^2)
//!
//! concave in a for every supported family. Optionally one observation is
//! left out (`skip`), which is what leave-one-out needs.

use crate::family::{Family, LN_2PI};
use crate::quad::{gk_adapt3, logsumexp, GhRule};
use rand_chacha::rand_core::RngCore;

pub struct Grp<'a> {
    pub y: &'a [f64],
    pub n: &'a [f64],
    pub cst: &'a [f64],
    pub off: &'a [f64],
    pub mu: f64,
    pub sigma: f64,
    pub se: f64,
    pub fam: Family,
    pub skip: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
pub struct ModeRes {
    pub m: f64,
    /// Negative second derivative of f at m (conditional precision).
    pub g: f64,
    /// Third derivative of the log-likelihood part at m (sum of ll''').
    pub t3: f64,
    pub iters: u32,
    pub converged: bool,
}

pub struct Adaptive {
    pub log_z: f64,
    pub mean: f64,
    pub var: f64,
    pub exceed: Vec<f64>,
}

pub const MODE_TOL: f64 = 1e-10;
const MODE_MAXIT: u32 = 300;

impl<'a> Grp<'a> {
    #[inline]
    fn incl(&self, i: usize) -> bool {
        self.skip != Some(i)
    }

    #[inline]
    pub fn ll_i(&self, i: usize, a: f64) -> f64 {
        self.fam.ll(self.y[i], a + self.off[i], self.n[i], self.se) + self.cst[i]
    }

    /// Log of the (unnormalised) conditional density, prior constant included.
    pub fn logq(&self, a: f64) -> f64 {
        let z = (a - self.mu) / self.sigma;
        let mut f = -0.5 * z * z - self.sigma.ln() - 0.5 * LN_2PI;
        for i in 0..self.y.len() {
            if self.incl(i) {
                f += self.ll_i(i, a);
            }
        }
        f
    }

    /// (logq, score) in one pass.
    pub fn logq_score(&self, a: f64) -> (f64, f64) {
        let z = (a - self.mu) / self.sigma;
        let mut f = -0.5 * z * z - self.sigma.ln() - 0.5 * LN_2PI;
        let mut s = -(a - self.mu) / (self.sigma * self.sigma);
        for i in 0..self.y.len() {
            if self.incl(i) {
                let eta = a + self.off[i];
                f += self.fam.ll(self.y[i], eta, self.n[i], self.se) + self.cst[i];
                s += self.fam.d123(self.y[i], eta, self.n[i], self.se).0;
            }
        }
        (f, s)
    }

    /// (score, conditional precision G, sum of ll''').
    pub fn derivs(&self, a: f64) -> (f64, f64, f64) {
        let p2 = 1.0 / (self.sigma * self.sigma);
        let mut s = (self.mu - a) * p2;
        let mut g = p2;
        let mut t = 0.0;
        for i in 0..self.y.len() {
            if self.incl(i) {
                let (d1, d2, d3) = self.fam.d123(self.y[i], a + self.off[i], self.n[i], self.se);
                s += d1;
                g -= d2;
                t += d3;
            }
        }
        (s, g, t)
    }

    /// Mode of f by safeguarded Newton. A bracket on the (monotone) score is
    /// found by expanding outward from `a0` with at least doubling steps;
    /// inside the bracket Newton steps are taken unless they leave the closed
    /// bracket or fail to halve relative to the step before last, in which
    /// case the bracket is bisected (rtsafe). Converges for any concave f and
    /// any start; the result is independent of `a0` up to MODE_TOL.
    pub fn mode(&self, a0: f64) -> ModeRes {
        let fail = |iters| ModeRes { m: f64::NAN, g: f64::NAN, t3: f64::NAN, iters, converged: false };
        if !(a0.is_finite() && self.mu.is_finite() && self.sigma > 0.0 && self.sigma.is_finite()) {
            return fail(0);
        }
        let (mut s, mut g, _) = self.derivs(a0);
        let mut iters = 1u32;
        if s.is_nan() || g.is_nan() {
            return fail(iters);
        }
        let mut m = a0;
        let (mut lo, mut hi);
        if s == 0.0 {
            let (_, g, t3) = self.derivs(m);
            return ModeRes { m, g, t3, iters, converged: true };
        }
        // Bracket search.
        let mut step = s / g;
        loop {
            if iters > MODE_MAXIT {
                return fail(iters);
            }
            let trial = m + step;
            let (st, gt, _) = self.derivs(trial);
            iters += 1;
            if st.is_nan() || gt.is_nan() {
                step *= 0.5;
                if step.abs() < 1e-300 {
                    return fail(iters);
                }
                continue;
            }
            if st == 0.0 || (st > 0.0) != (s > 0.0) {
                if s > 0.0 {
                    lo = m;
                    hi = trial;
                } else {
                    lo = trial;
                    hi = m;
                }
                m = trial;
                s = st;
                g = gt;
                break;
            }
            let newton = st / gt;
            m = trial;
            s = st;
            let mag = (2.0 * step.abs()).max(newton.abs());
            step = if s > 0.0 { mag } else { -mag };
        }
        // rtsafe inside [lo, hi].
        let mut dxold = hi - lo;
        let mut dx = dxold;
        loop {
            if s > 0.0 {
                lo = m;
            } else if s < 0.0 {
                hi = m;
            } else {
                break;
            }
            let newton = s / g;
            let cand = m + newton;
            let bisect = !cand.is_finite() || cand < lo || cand > hi || newton.abs() > 0.5 * dxold.abs();
            let next = if bisect { 0.5 * (lo + hi) } else { cand };
            dxold = dx;
            dx = next - m;
            m = next;
            let gm = if g.is_finite() && g > 0.0 { g } else { 1.0 };
            if dx.abs() * gm.sqrt() < MODE_TOL || lo == hi {
                break;
            }
            let (s2, g2, _) = self.derivs(m);
            iters += 1;
            s = s2;
            g = g2;
            if iters > MODE_MAXIT {
                let (_, g, t3) = self.derivs(m);
                return ModeRes { m, g, t3, iters, converged: false };
            }
        }
        let (_, g, t3) = self.derivs(m);
        ModeRes { m, g, t3, iters, converged: g.is_finite() && g > 0.0 }
    }

    /// AGHQ terms at the mode: returns (ln scale, nodes u_k, a_k = lwx_k + logq(u_k)).
    pub fn aghq_terms(&self, md: &ModeRes, rule: &GhRule) -> (f64, Vec<f64>, Vec<f64>) {
        let scale = std::f64::consts::SQRT_2 / md.g.sqrt();
        let u: Vec<f64> = rule.x.iter().map(|x| md.m + scale * x).collect();
        let a: Vec<f64> = u.iter().zip(rule.lwx.iter()).map(|(uk, l)| l + self.logq(*uk)).collect();
        (scale.ln(), u, a)
    }

    /// log Z = log INT exp(f(a)) da by AGHQ centred at the mode.
    pub fn log_marginal(&self, md: &ModeRes, rule: &GhRule) -> f64 {
        let (ls, _, a) = self.aghq_terms(md, rule);
        ls + logsumexp(&a)
    }

    /// Conditional mean and variance from the AGHQ weights.
    pub fn mean_var(&self, md: &ModeRes, rule: &GhRule) -> (f64, f64) {
        let (_, u, a) = self.aghq_terms(md, rule);
        let lz = logsumexp(&a);
        let mut mean = 0.0;
        for k in 0..u.len() {
            mean += (a[k] - lz).exp() * u[k];
        }
        let mut var = 0.0;
        for k in 0..u.len() {
            let d = u[k] - mean;
            var += (a[k] - lz).exp() * d * d;
        }
        (mean, var)
    }

    /// Integration range [L, R] beyond which f(a) < f(m) - 60. Log-concavity
    /// bounds the neglected mass by about e^-60 times the range.
    fn range(&self, md: &ModeRes, lq_m: f64) -> (f64, f64) {
        let s = 1.0 / md.g.sqrt();
        let mut left = md.m - s;
        for k in 0..80 {
            left = md.m - s * 2f64.powi(k);
            if self.logq(left) - lq_m < -60.0 {
                break;
            }
        }
        let mut right = md.m + s;
        for k in 0..80 {
            right = md.m + s * 2f64.powi(k);
            if self.logq(right) - lq_m < -60.0 {
                break;
            }
        }
        (left, right)
    }

    /// log Z, mean, variance and P(alpha > c) for each threshold, by
    /// adaptive Gauss-Kronrod over [L, R] with the thresholds and
    /// m, m +/- s, m +/- 3s as breakpoints. Unlike a fixed Gauss-Hermite
    /// rule this stays accurate when the conditional is strongly skewed
    /// (e.g. Poisson y = 0 with a diffuse prior), and it integrates the step
    /// functions of the exceedance probabilities exactly at the breakpoints.
    pub fn adaptive(&self, md: &ModeRes, thresholds: &[f64]) -> Adaptive {
        let lq_m = self.logq(md.m);
        let (left, right) = self.range(md, lq_m);
        let s = 1.0 / md.g.sqrt();
        let m = md.m;
        let mut br: Vec<f64> = vec![left, right];
        for c in [m - 3.0 * s, m - s, m, m + s, m + 3.0 * s].iter().chain(thresholds.iter()) {
            if *c > left && *c < right {
                br.push(*c);
            }
        }
        br.sort_by(|a, b| a.partial_cmp(b).unwrap());
        br.dedup();
        // One vector-valued pass: f scaled to 1 at the mode (integral O(s)),
        // with moments about the mode (O(s^2), O(s^3)) to avoid cancellation.
        // Tolerance is relative to those scales; 1e-11 is far above rounding
        // noise, so the subdivision terminates quickly.
        let tol = [1e-11 * s, 1e-11 * s * s, 1e-11 * s * s * s];
        let mut f = |a: f64| {
            let w = (self.logq(a) - lq_m).exp();
            let d = a - m;
            [w, d * w, d * d * w]
        };
        let parts: Vec<[f64; 3]> = br.windows(2).map(|w| gk_adapt3(&mut f, w[0], w[1], &tol, 0)).collect();
        let p0: Vec<f64> = parts.iter().map(|v| v[0]).collect();
        let p1: f64 = parts.iter().map(|v| v[1]).sum();
        let p2: f64 = parts.iter().map(|v| v[2]).sum();
        let z: f64 = p0.iter().sum();
        let e1 = p1 / z;
        let exceed = thresholds
            .iter()
            .map(|c| {
                if *c <= left {
                    return 1.0;
                }
                if *c >= right {
                    return 0.0;
                }
                let mut above = 0.0;
                for (p, w) in p0.iter().zip(br.windows(2)) {
                    if w[0] >= *c {
                        above += p;
                    }
                }
                above / z
            })
            .collect();
        Adaptive { log_z: z.ln() + lq_m, mean: m + e1, var: p2 / z - e1 * e1, exceed }
    }

    /// One exact draw from the conditional by adaptive rejection sampling
    /// (Gilks & Wild 1992, tangent-based upper hull, chord squeeze).
    pub fn draw<R: RngCore>(&self, md: &ModeRes, rng: &mut R) -> f64 {
        let lq_m = self.logq(md.m);
        let s = 1.0 / md.g.sqrt();
        let eval = |x: f64| {
            let (f, d) = self.logq_score(x);
            (f - lq_m, d)
        };
        let mut xs: Vec<f64> = vec![md.m - 2.0 * s, md.m, md.m + 2.0 * s];
        let mut hs = Vec::with_capacity(64);
        let mut ds = Vec::with_capacity(64);
        for x in &xs {
            let (h, d) = eval(*x);
            hs.push(h);
            ds.push(d);
        }
        // Make sure the outer tangents slope inwards (they do for a strictly
        // concave f with m the mode; this guards against numerical ties).
        let mut k = 0;
        while ds[0] <= 0.0 && k < 60 {
            let x = md.m - s * 2f64.powi(k + 2);
            let (h, d) = eval(x);
            xs.insert(0, x);
            hs.insert(0, h);
            ds.insert(0, d);
            k += 1;
        }
        k = 0;
        while *ds.last().unwrap() >= 0.0 && k < 60 {
            let x = md.m + s * 2f64.powi(k + 2);
            let (h, d) = eval(x);
            xs.push(x);
            hs.push(h);
            ds.push(d);
            k += 1;
        }
        for _ in 0..10_000 {
            let n = xs.len();
            // Tangent intersections z_i between points i and i+1.
            let mut z = Vec::with_capacity(n - 1);
            for i in 0..n - 1 {
                let dd = ds[i] - ds[i + 1];
                let zi = if dd.abs() > 1e-14 * (ds[i].abs() + ds[i + 1].abs() + 1e-300) {
                    (hs[i + 1] - hs[i] - xs[i + 1] * ds[i + 1] + xs[i] * ds[i]) / dd
                } else {
                    0.5 * (xs[i] + xs[i + 1])
                };
                z.push(zi.max(xs[i]).min(xs[i + 1]));
            }
            // Log masses of the exponential segments of the upper hull.
            let up = |i: usize, x: f64| hs[i] + (x - xs[i]) * ds[i];
            let mut lm = Vec::with_capacity(n);
            for i in 0..n {
                let v = if i == 0 {
                    up(0, z[0]) - ds[0].ln()
                } else if i == n - 1 {
                    up(i, z[i - 1]) - (-ds[i]).ln()
                } else {
                    let a = up(i, z[i - 1]);
                    let w = z[i] - z[i - 1];
                    let t = ds[i] * w;
                    if t.abs() < 1e-12 {
                        a + w.max(1e-300).ln()
                    } else if t > 30.0 {
                        a + t - ds[i].ln()
                    } else {
                        a + (t.exp_m1() / ds[i]).ln()
                    }
                };
                lm.push(v);
            }
            let ltot = logsumexp(&lm);
            let u1 = unif(rng);
            let mut acc = 0.0;
            let mut seg = n - 1;
            for i in 0..n {
                acc += (lm[i] - ltot).exp();
                if u1 <= acc {
                    seg = i;
                    break;
                }
            }
            let u2 = unif(rng);
            let x = if seg == 0 {
                z[0] + u2.ln() / ds[0]
            } else if seg == n - 1 {
                z[n - 2] + u2.ln() / ds[n - 1]
            } else {
                let left = z[seg - 1];
                let right = z[seg];
                let w = right - left;
                let t = ds[seg] * w;
                if t.abs() < 1e-12 {
                    left + u2 * w
                } else if t > 0.0 {
                    right + (u2 + (1.0 - u2) * (-t).exp()).ln() / ds[seg]
                } else {
                    left + (u2 * t.exp_m1()).ln_1p() / ds[seg]
                }
            };
            if !x.is_finite() {
                continue;
            }
            let ux = up(seg, x);
            // Squeeze.
            let lx = if x >= xs[0] && x <= xs[n - 1] {
                let j = match xs.iter().position(|v| *v > x) {
                    Some(p) => p.max(1) - 1,
                    None => n - 2,
                };
                ((xs[j + 1] - x) * hs[j] + (x - xs[j]) * hs[j + 1]) / (xs[j + 1] - xs[j])
            } else {
                f64::NEG_INFINITY
            };
            let lw = unif(rng).ln();
            if lw <= lx - ux {
                return x;
            }
            let (hx, dx) = eval(x);
            let accept = lw <= hx - ux;
            if n < 64 && hx.is_finite() && dx.is_finite() {
                let pos = xs.iter().position(|v| *v > x).unwrap_or(n);
                if !(pos > 0 && xs[pos - 1] == x) {
                    xs.insert(pos, x);
                    hs.insert(pos, hx);
                    ds.insert(pos, dx);
                }
            }
            if accept {
                return x;
            }
        }
        f64::NAN
    }
}

/// Uniform on the open interval (0, 1).
#[inline]
pub fn unif<R: RngCore>(rng: &mut R) -> f64 {
    ((rng.next_u64() >> 11) as f64 + 0.5) * (1.0 / 9_007_199_254_740_992.0)
}
