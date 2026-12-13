# Independent R references for the engine tests. Nothing here calls hcond.

ll_ref <- function(y, eta, family, n = 1, se = 1) {
  switch(family,
    bernoulli = stats::dbinom(y, 1, stats::plogis(eta), log = TRUE),
    binomial  = stats::dbinom(y, n, stats::plogis(eta), log = TRUE),
    poisson   = stats::dpois(y, exp(eta), log = TRUE),
    gaussian  = stats::dnorm(y, eta, se, log = TRUE))
}

# log conditional density of one group's intercept, prior constant included
logq_ref <- function(a, y, off, mu, sigma, family, n = 1, se = 1) {
  vapply(a, function(ai) sum(ll_ref(y, ai + off, family, n, se)) +
           stats::dnorm(ai, mu, sigma, log = TRUE), numeric(1))
}

score_ref <- function(a, y, off, mu, sigma, family, n = 1, se = 1) {
  eta <- a + off
  d1 <- switch(family,
    bernoulli = y - stats::plogis(eta),
    binomial  = y - n * stats::plogis(eta),
    poisson   = y - exp(eta),
    gaussian  = (y - eta) / se^2)
  sum(d1) + (mu - a) / sigma^2
}

prec_ref <- function(a, off, sigma, family, n = 1, se = 1) {
  eta <- a + off
  w <- switch(family,
    bernoulli = stats::plogis(eta) * (1 - stats::plogis(eta)),
    binomial  = n * stats::plogis(eta) * (1 - stats::plogis(eta)),
    poisson   = exp(eta),
    gaussian  = rep(1 / se^2, length(eta)))
  sum(w) + 1 / sigma^2
}

mode_ref <- function(y, off, mu, sigma, family, n = 1, se = 1) {
  f <- function(a) score_ref(a, y, off, mu, sigma, family, n, se)
  stats::uniroot(f, c(mu - 1, mu + 1), extendInt = "downX", tol = 1e-14,
                 maxiter = 10000)$root
}

# log Z by stats::integrate, split at the mode
logZ_ref <- function(y, off, mu, sigma, family, n = 1, se = 1) {
  m <- mode_ref(y, off, mu, sigma, family, n, se)
  lm <- logq_ref(m, y, off, mu, sigma, family, n, se)
  f <- function(a) exp(logq_ref(a, y, off, mu, sigma, family, n, se) - lm)
  I <- stats::integrate(f, -Inf, m, rel.tol = 1e-12, subdivisions = 2000L)$value +
    stats::integrate(f, m, Inf, rel.tol = 1e-12, subdivisions = 2000L)$value
  log(I) + lm
}

moments_ref <- function(y, off, mu, sigma, family, thresholds = numeric(0), n = 1, se = 1) {
  m <- mode_ref(y, off, mu, sigma, family, n, se)
  lm <- logq_ref(m, y, off, mu, sigma, family, n, se)
  f <- function(a) exp(logq_ref(a, y, off, mu, sigma, family, n, se) - lm)
  int <- function(g, lo, hi) stats::integrate(function(a) g(a) * f(a), lo, hi,
                                              rel.tol = 1e-12, subdivisions = 2000L)$value
  one <- function(a) rep(1, length(a))
  Z <- int(one, -Inf, m) + int(one, m, Inf)
  mean <- (int(identity, -Inf, m) + int(identity, m, Inf)) / Z
  sq <- function(a) (a - mean)^2
  var <- (int(sq, -Inf, m) + int(sq, m, Inf)) / Z
  ex <- vapply(thresholds, function(c) int(one, c, Inf) / Z, numeric(1))
  list(mean = mean, var = var, exceed = ex)
}

rand_group <- function(family, n_j, mu_true, sigma_true, extreme = NULL) {
  off <- stats::rnorm(n_j, 0, 0.7)
  a <- stats::rnorm(1, mu_true, sigma_true)
  n <- if (family == "binomial") sample(1:20, n_j, replace = TRUE) else rep(1, n_j)
  y <- switch(family,
    bernoulli = stats::rbinom(n_j, 1, stats::plogis(a + off)),
    binomial  = stats::rbinom(n_j, n, stats::plogis(a + off)),
    poisson   = stats::rpois(n_j, exp(pmin(a + off, 6))),
    gaussian  = stats::rnorm(n_j, a + off, 1))
  if (identical(extreme, "zeros") && family != "gaussian") y[] <- 0
  if (identical(extreme, "ones") && family %in% c("bernoulli", "binomial")) y <- n
  list(y = y, off = off, n = n)
}
