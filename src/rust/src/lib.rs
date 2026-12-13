//! hcond: per-group conditional engine for hierarchical models with one
//! grouping factor and a scalar random intercept.
//!
//! Data arrive sorted by group, with `starts` (length J + 1) giving each
//! group's slice. Per-draw quantities: `off` is N x S column-major (draw s's
//! offsets contiguous), `mu`, `sigma`, `se` have length S. Outputs indexed
//! (draw s, group j) are returned as vectors of length J * S with element
//! s * J + j, i.e. a J x S column-major matrix that R transposes.
//!
//! Every batched routine is deterministic given its inputs (and seed): work
//! is split by draw (or by group for leave-one-out), each unit is computed
//! independently, and random numbers come from one ChaCha8 stream per draw.

use extendr_api::prelude::*;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

mod cond;
mod family;
mod quad;

use cond::{Grp, ModeRes};
use family::Family;
use quad::{logsumexp, GhRule};

struct Problem<'a> {
    y: &'a [f64],
    n: &'a [f64],
    cst: &'a [f64],
    starts: Vec<usize>,
    off: &'a [f64],
    mu: &'a [f64],
    sigma: &'a [f64],
    se: &'a [f64],
    fam: Family,
    nobs: usize,
    ngrp: usize,
    ndraw: usize,
}

impl<'a> Problem<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        y: &'a [f64], n: &'a [f64], cst: &'a [f64], starts: &'a [i32], off: &'a [f64],
        mu: &'a [f64], sigma: &'a [f64], se: &'a [f64], family: &str,
    ) -> std::result::Result<Problem<'a>, String> {
        let fam = Family::parse(family)?;
        let nobs = y.len();
        if n.len() != nobs || cst.len() != nobs {
            return Err("y, trials and cst must have equal length".into());
        }
        if starts.len() < 2 || starts[0] != 0 || starts[starts.len() - 1] as usize != nobs {
            return Err("starts must run from 0 to length(y)".into());
        }
        if starts.windows(2).any(|w| w[1] <= w[0]) {
            return Err("every group must contain at least one observation".into());
        }
        let ndraw = mu.len();
        if sigma.len() != ndraw || se.len() != ndraw || off.len() != nobs * ndraw {
            return Err("mu, sigma, sigma_e must have length S and offset N * S".into());
        }
        Ok(Problem {
            y, n, cst, starts: starts.iter().map(|v| *v as usize).collect(), off, mu, sigma, se,
            fam, nobs, ngrp: starts.len() - 1, ndraw,
        })
    }

    fn grp(&self, s: usize, j: usize, skip: Option<usize>) -> Grp<'_> {
        let (a, b) = (self.starts[j], self.starts[j + 1]);
        let o = &self.off[s * self.nobs..(s + 1) * self.nobs];
        Grp {
            y: &self.y[a..b], n: &self.n[a..b], cst: &self.cst[a..b], off: &o[a..b],
            mu: self.mu[s], sigma: self.sigma[s], se: self.se[s], fam: self.fam, skip,
        }
    }
}

fn pool(threads: i32) -> rayon::ThreadPool {
    let t = if threads < 1 { 1 } else { threads as usize };
    rayon::ThreadPoolBuilder::new().num_threads(t).build().expect("thread pool")
}

fn err(msg: String) -> Error {
    Error::Other(msg)
}

fn parse_method(method: &str) -> extendr_api::Result<bool> {
    match method {
        "aghq" => Ok(false),
        "adaptive" => Ok(true),
        _ => Err(err(format!("method must be 'aghq' or 'adaptive', not '{method}'"))),
    }
}

/// Standardised skewness |t3| s^3 below which the 15-node Gauss-Hermite rule
/// is accurate to about 1e-9 (tests/testthat/test-engine.R).
const AUTO_SKEW: f64 = 0.05;

/// Conditional modes and precisions for every (draw, group).
/// @noRd
/// @keywords internal
#[extendr]
#[allow(clippy::too_many_arguments)]
fn hc_mode(
    y: &[f64], trials: &[f64], cst: &[f64], starts: &[i32], off: &[f64], mu: &[f64],
    sigma: &[f64], se: &[f64], family: &str, warm: &[f64], threads: i32,
) -> extendr_api::Result<List> {
    let p = Problem::new(y, trials, cst, starts, off, mu, sigma, se, family).map_err(err)?;
    let (jn, sn) = (p.ngrp, p.ndraw);
    if !warm.is_empty() && warm.len() != jn * sn {
        return Err(err("warm must be empty or of length J * S".into()));
    }
    let res: Vec<Vec<ModeRes>> = pool(threads).install(|| {
        (0..sn)
            .into_par_iter()
            .map(|s| {
                (0..jn)
                    .map(|j| {
                        let a0 = if warm.is_empty() { p.mu[s] } else { warm[s * jn + j] };
                        p.grp(s, j, None).mode(a0)
                    })
                    .collect()
            })
            .collect()
    });
    let flat: Vec<&ModeRes> = res.iter().flatten().collect();
    Ok(list!(
        m = flat.iter().map(|r| r.m).collect::<Vec<f64>>(),
        G = flat.iter().map(|r| r.g).collect::<Vec<f64>>(),
        t3 = flat.iter().map(|r| r.t3).collect::<Vec<f64>>(),
        iters = flat.iter().map(|r| r.iters as i32).collect::<Vec<i32>>(),
        converged = flat.iter().map(|r| r.converged).collect::<Vec<bool>>()
    ))
}

/// log marginal likelihood of each group, by AGHQ at the mode.
/// @noRd
/// @keywords internal
#[extendr]
#[allow(clippy::too_many_arguments)]
fn hc_log_marginal(
    y: &[f64], trials: &[f64], cst: &[f64], starts: &[i32], off: &[f64], mu: &[f64],
    sigma: &[f64], se: &[f64], family: &str, n_quad: i32, method: &str, threads: i32,
) -> extendr_api::Result<List> {
    let p = Problem::new(y, trials, cst, starts, off, mu, sigma, se, family).map_err(err)?;
    let rule = GhRule::new(n_quad.max(1) as usize);
    let adaptive = parse_method(method)?;
    let (jn, sn) = (p.ngrp, p.ndraw);
    let res: Vec<Vec<(f64, bool)>> = pool(threads).install(|| {
        (0..sn)
            .into_par_iter()
            .map(|s| {
                (0..jn)
                    .map(|j| {
                        let g = p.grp(s, j, None);
                        let md = g.mode(p.mu[s]);
                        if !md.converged {
                            (f64::NAN, false)
                        } else if adaptive {
                            (g.adaptive(&md, &[]).log_z, true)
                        } else {
                            (g.log_marginal(&md, &rule), true)
                        }
                    })
                    .collect()
            })
            .collect()
    });
    let flat: Vec<&(f64, bool)> = res.iter().flatten().collect();
    Ok(list!(
        logZ = flat.iter().map(|r| r.0).collect::<Vec<f64>>(),
        converged = flat.iter().map(|r| r.1).collect::<Vec<bool>>()
    ))
}

/// Leave-one-out log predictive densities log p(y_i | y_{j \ i}, theta_s)
/// = log Z_j - log Z_{j \ i}, following rbloo's rule: every fold reuses the
/// whole-group AGHQ nodes unless its leverage w_i s_j^2, maximised over
/// draws, exceeds lev_cut, in which case Z_{j \ i} gets its own rule.
/// Returns an N x S column-major vector (element s * N + i, sorted order).
/// @noRd
/// @keywords internal
#[extendr]
#[allow(clippy::too_many_arguments)]
fn hc_loo(
    y: &[f64], trials: &[f64], cst: &[f64], starts: &[i32], off: &[f64], mu: &[f64],
    sigma: &[f64], se: &[f64], family: &str, n_quad: i32, lev_cut: f64, threads: i32,
) -> extendr_api::Result<List> {
    let p = Problem::new(y, trials, cst, starts, off, mu, sigma, se, family).map_err(err)?;
    let rule = GhRule::new(n_quad.max(1) as usize);
    let (jn, sn, nn) = (p.ngrp, p.ndraw, p.nobs);
    // Per group: (S x n_j block, number of refitted folds, non-converged solves)
    let blocks: Vec<(Vec<f64>, usize, usize)> = pool(threads).install(|| {
        (0..jn)
            .into_par_iter()
            .map(|j| {
                let nj = p.starts[j + 1] - p.starts[j];
                let mut out = vec![f64::NAN; sn * nj];
                let mut nonconv = 0usize;
                let mut modes = Vec::with_capacity(sn);
                let mut warm = f64::NAN;
                let mut max_lev = vec![0.0f64; nj];
                for s in 0..sn {
                    let g = p.grp(s, j, None);
                    let a0 = if warm.is_finite() { warm } else { p.mu[s] };
                    let md = g.mode(a0);
                    if !md.converged {
                        nonconv += 1;
                    } else {
                        warm = md.m;
                        let s2 = 1.0 / md.g;
                        for i in 0..nj {
                            let w = -g.fam.d123(g.y[i], md.m + g.off[i], g.n[i], g.se).1;
                            max_lev[i] = max_lev[i].max(w * s2);
                        }
                    }
                    modes.push(md);
                }
                let refit: Vec<bool> = max_lev.iter().map(|l| *l > lev_cut).collect();
                for s in 0..sn {
                    let md = &modes[s];
                    if !md.converged {
                        continue;
                    }
                    let g = p.grp(s, j, None);
                    // Per-observation log-likelihood at the K nodes, computed
                    // once and reused for log Z_j and every fold.
                    let scale = std::f64::consts::SQRT_2 / md.g.sqrt();
                    let ls = scale.ln();
                    let kn = rule.x.len();
                    let u: Vec<f64> = rule.x.iter().map(|x| md.m + scale * x).collect();
                    let mut llk = vec![0.0; nj * kn];
                    let mut a: Vec<f64> = (0..kn)
                        .map(|k| {
                            let z = (u[k] - g.mu) / g.sigma;
                            rule.lwx[k] - 0.5 * z * z - g.sigma.ln() - 0.5 * family::LN_2PI
                        })
                        .collect();
                    for i in 0..nj {
                        for k in 0..kn {
                            let v = g.ll_i(i, u[k]);
                            llk[i * kn + k] = v;
                            a[k] += v;
                        }
                    }
                    let lz = ls + logsumexp(&a);
                    for i in 0..nj {
                        let lzm = if nj == 1 {
                            0.0
                        } else if refit[i] {
                            let gi = p.grp(s, j, Some(i));
                            let mi = gi.mode(md.m);
                            if !mi.converged {
                                nonconv += 1;
                                f64::NAN
                            } else {
                                gi.log_marginal(&mi, &rule)
                            }
                        } else {
                            let b: Vec<f64> = (0..kn).map(|k| a[k] - llk[i * kn + k]).collect();
                            ls + logsumexp(&b)
                        };
                        out[s * nj + i] = lz - lzm;
                    }
                }
                let nref = refit.iter().filter(|r| **r).count();
                (out, nref, nonconv)
            })
            .collect()
    });
    let mut lp = vec![f64::NAN; nn * sn];
    let mut refit_folds = 0usize;
    let mut nonconv = 0usize;
    for (j, (blk, nref, nc)) in blocks.iter().enumerate() {
        let (a, b) = (p.starts[j], p.starts[j + 1]);
        let nj = b - a;
        for s in 0..sn {
            lp[s * nn + a..s * nn + b].copy_from_slice(&blk[s * nj..(s + 1) * nj]);
        }
        refit_folds += nref;
        nonconv += nc;
    }
    Ok(list!(lp = lp, refit_folds = refit_folds as i32, nonconverged = nonconv as i32))
}

/// Conditional mean, variance and exceedance probabilities per (draw, group).
/// exceed is returned with element (s * J + j) * C + c.
/// @noRd
/// @keywords internal
#[extendr]
#[allow(clippy::too_many_arguments)]
fn hc_summary(
    y: &[f64], trials: &[f64], cst: &[f64], starts: &[i32], off: &[f64], mu: &[f64],
    sigma: &[f64], se: &[f64], family: &str, thresholds: &[f64], n_quad: i32, method: &str,
    threads: i32,
) -> extendr_api::Result<List> {
    let p = Problem::new(y, trials, cst, starts, off, mu, sigma, se, family).map_err(err)?;
    let rule = GhRule::new(n_quad.max(1) as usize);
    let (auto, adaptive) = if method == "auto" { (true, false) } else { (false, parse_method(method)?) };
    let (jn, sn) = (p.ngrp, p.ndraw);
    let res: Vec<Vec<(f64, f64, Vec<f64>, ModeRes)>> = pool(threads).install(|| {
        (0..sn)
            .into_par_iter()
            .map(|s| {
                (0..jn)
                    .map(|j| {
                        let g = p.grp(s, j, None);
                        let md = g.mode(p.mu[s]);
                        if !md.converged {
                            return (f64::NAN, f64::NAN, vec![f64::NAN; thresholds.len()], md);
                        }
                        let skew = md.t3.abs() / (md.g * md.g.sqrt());
                        let use_adaptive = adaptive || (auto && (!thresholds.is_empty() || skew >= AUTO_SKEW));
                        if use_adaptive {
                            let a = g.adaptive(&md, thresholds);
                            (a.mean, a.var, a.exceed, md)
                        } else {
                            let (mean, var) = g.mean_var(&md, &rule);
                            let ex = if thresholds.is_empty() { vec![] } else { g.adaptive(&md, thresholds).exceed };
                            (mean, var, ex, md)
                        }
                    })
                    .collect()
            })
            .collect()
    });
    let flat: Vec<&(f64, f64, Vec<f64>, ModeRes)> = res.iter().flatten().collect();
    Ok(list!(
        mean = flat.iter().map(|r| r.0).collect::<Vec<f64>>(),
        var = flat.iter().map(|r| r.1).collect::<Vec<f64>>(),
        exceed = flat.iter().flat_map(|r| r.2.iter().cloned()).collect::<Vec<f64>>(),
        m = flat.iter().map(|r| r.3.m).collect::<Vec<f64>>(),
        G = flat.iter().map(|r| r.3.g).collect::<Vec<f64>>(),
        converged = flat.iter().map(|r| r.3.converged).collect::<Vec<bool>>()
    ))
}

/// One exact conditional draw per (draw, group) by adaptive rejection
/// sampling. Draw s uses ChaCha8 stream s of the given seed.
/// @noRd
/// @keywords internal
#[extendr]
#[allow(clippy::too_many_arguments)]
fn hc_draw(
    y: &[f64], trials: &[f64], cst: &[f64], starts: &[i32], off: &[f64], mu: &[f64],
    sigma: &[f64], se: &[f64], family: &str, seed: f64, threads: i32,
) -> extendr_api::Result<List> {
    let p = Problem::new(y, trials, cst, starts, off, mu, sigma, se, family).map_err(err)?;
    let (jn, sn) = (p.ngrp, p.ndraw);
    let seed = seed.abs() as u64;
    let res: Vec<Vec<f64>> = pool(threads).install(|| {
        (0..sn)
            .into_par_iter()
            .map(|s| {
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                rng.set_stream(s as u64);
                (0..jn)
                    .map(|j| {
                        let g = p.grp(s, j, None);
                        let md = g.mode(p.mu[s]);
                        if md.converged { g.draw(&md, &mut rng) } else { f64::NAN }
                    })
                    .collect()
            })
            .collect()
    });
    Ok(list!(alpha = res.into_iter().flatten().collect::<Vec<f64>>()))
}

/// Gauss-Hermite rule (physicists'), for testing.
/// @noRd
/// @keywords internal
#[extendr]
fn hc_gh_rule(n: i32) -> List {
    let (x, w) = quad::gauher(n.max(1) as usize);
    list!(x = x, w = w)
}

extendr_module! {
    mod hcond;
    fn hc_mode;
    fn hc_log_marginal;
    fn hc_loo;
    fn hc_summary;
    fn hc_draw;
    fn hc_gh_rule;
}
