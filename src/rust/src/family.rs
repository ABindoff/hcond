//! Observation families: log-likelihood and its first three derivatives in
//! the linear predictor eta. Normalising constants that depend only on the
//! data (log choose(n, y), -log y!) are computed in R and passed per
//! observation as `cst`, so they are not repeated here.

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Family {
    Bernoulli,
    Binomial,
    Poisson,
    Gaussian,
}

pub const LN_2PI: f64 = 1.837_877_066_409_345_5;

#[inline]
pub fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

#[inline]
pub fn plogis(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

impl Family {
    pub fn parse(s: &str) -> Result<Family, String> {
        match s {
            "bernoulli" => Ok(Family::Bernoulli),
            "binomial" => Ok(Family::Binomial),
            "poisson" => Ok(Family::Poisson),
            "gaussian" => Ok(Family::Gaussian),
            _ => Err(format!("unsupported family '{s}'")),
        }
    }

    /// Log-likelihood of one observation without the data-only constant.
    /// `n` is the number of trials (binomial; 1 otherwise), `se` the residual
    /// standard deviation (gaussian; ignored otherwise).
    #[inline]
    pub fn ll(&self, y: f64, eta: f64, n: f64, se: f64) -> f64 {
        match self {
            Family::Bernoulli => y * eta - softplus(eta),
            Family::Binomial => y * eta - n * softplus(eta),
            Family::Poisson => y * eta - eta.exp(),
            Family::Gaussian => {
                let r = (y - eta) / se;
                -0.5 * r * r - se.ln() - 0.5 * LN_2PI
            }
        }
    }

    /// (d1, d2, d3): first, second and third derivatives of `ll` in eta.
    #[inline]
    pub fn d123(&self, y: f64, eta: f64, n: f64, se: f64) -> (f64, f64, f64) {
        match self {
            Family::Bernoulli | Family::Binomial => {
                let p = plogis(eta);
                let w = n * p * (1.0 - p);
                (y - n * p, -w, -w * (1.0 - 2.0 * p))
            }
            Family::Poisson => {
                let mu = eta.exp();
                (y - mu, -mu, -mu)
            }
            Family::Gaussian => ((y - eta) / (se * se), -1.0 / (se * se), 0.0),
        }
    }
}
