#' Grouped data for the conditional engine
#'
#' Sorts the observations by group once and precomputes the data-only
#' normalising constants, so that every engine call works on contiguous
#' per-group slices.
#'
#' @param y Response vector (0/1 for Bernoulli, counts for binomial and
#'   Poisson, real for Gaussian).
#' @param group Grouping factor or integer vector; every level must occur.
#' @param family One of "bernoulli", "binomial", "poisson", "gaussian".
#' @param trials Number of trials per observation (binomial only).
#' @param x An object of class "hcond_data".
#' @param ... Unused.
#' @return `hcond_data()` returns an object of class "hcond_data": a list
#'   with the responses `y`, trials `trials` and data-only log normalising
#'   constants `cst`, all sorted by group; `starts`, the 0-based offsets of
#'   each group's slice (length J + 1); `order`, the permutation that sorts
#'   the original observations; `group_levels`; `family`; the number of
#'   observations `N` and groups `J`; and the group sizes `n_j`. `print()`
#'   returns `x` invisibly.
#' @examples
#' set.seed(1)
#' grp <- rep(c("a", "b", "c"), times = c(2, 5, 10))
#' d <- hcond_data(rbinom(17, 1, 0.4), grp, "bernoulli")
#' d
#' hcond_data(rbinom(17, 8, 0.4), grp, "binomial", trials = 8)
#' @export
hcond_data <- function(y, group, family = c("bernoulli", "binomial", "poisson", "gaussian"),
                       trials = NULL) {
  family <- match.arg(family)
  y <- as.numeric(y)
  N <- length(y)
  if (length(group) != N) stop("y and group must have the same length")
  g <- if (is.factor(group)) droplevels(group) else factor(group)
  gi <- as.integer(g)
  if (anyNA(gi) || anyNA(y)) stop("missing values in y or group")
  n_tr <- if (family == "binomial") {
    if (is.null(trials)) stop("trials are required for the binomial family")
    as.numeric(rep_len(trials, N))
  } else rep(1, N)
  switch(family,
    bernoulli = if (!all(y %in% c(0, 1))) stop("Bernoulli responses must be 0 or 1"),
    binomial  = if (any(y < 0 | y > n_tr | y != round(y))) stop("binomial responses must be integers in [0, trials]"),
    poisson   = if (any(y < 0 | y != round(y))) stop("Poisson responses must be non-negative integers"),
    gaussian  = NULL)
  ord <- order(gi, seq_len(N))
  cst <- switch(family,
    binomial = lchoose(n_tr, y),
    poisson  = -lgamma(y + 1),
    rep(0, N))
  J <- nlevels(g)
  structure(list(
    y = y[ord], trials = n_tr[ord], cst = cst[ord],
    starts = as.integer(c(0L, cumsum(tabulate(gi, J)))),
    order = ord, group_levels = levels(g), family = family, N = N, J = J,
    n_j = tabulate(gi, J)), class = "hcond_data")
}

#' @rdname hcond_data
#' @export
print.hcond_data <- function(x, ...) {
  cat(sprintf("hcond_data: %s family, %d observations in %d groups (sizes %d to %d)\n",
              x$family, x$N, x$J, min(x$n_j), max(x$n_j)))
  invisible(x)
}

# Validate and arrange the per-draw inputs. offset: S x N matrix (draws by
# observations, original order) or a length-N vector shared by all draws.
.hc_args <- function(data, offset, mu, sigma, sigma_e) {
  if (!inherits(data, "hcond_data")) stop("data must come from hcond_data()")
  N <- data$N
  if (is.null(dim(offset))) {
    if (length(offset) == 1L) offset <- rep(offset, N)
    if (length(offset) != N) stop("offset must be an S x N matrix or a length-N vector")
    S <- max(length(mu), length(sigma))
    offset <- matrix(offset, S, N, byrow = TRUE)
  }
  offset <- as.matrix(offset)
  if (ncol(offset) != N) stop("offset must have one column per observation")
  S <- nrow(offset)
  mu <- as.numeric(rep_len(mu, S))
  sigma <- as.numeric(rep_len(sigma, S))
  if (any(!is.finite(sigma) | sigma <= 0)) stop("sigma must be positive and finite")
  se <- if (data$family == "gaussian") {
    if (is.null(sigma_e)) stop("sigma_e (residual SD) is required for the gaussian family")
    as.numeric(rep_len(sigma_e, S))
  } else rep(1, S)
  off <- t(offset[, data$order, drop = FALSE])     # N x S, sorted, draw-contiguous
  storage.mode(off) <- "double"
  list(off = as.numeric(off), mu = mu, sigma = sigma, se = se, S = S)
}

.hc_threads <- function(threads) {
  if (is.null(threads)) threads <- getOption("hcond.threads", 1L)
  as.integer(max(1L, threads))
}

.as_SJ <- function(v, data, S) {
  m <- t(matrix(v, data$J, S))
  colnames(m) <- data$group_levels
  m
}

#' Conditional modes and precisions
#'
#' For every draw s and group j, the mode m_j and the conditional precision
#' G_j (negative second derivative of the log conditional at the mode) of
#' alpha_j | theta_s, y_j, where alpha_j ~ N(mu_s, sigma_s^2) and observation
#' i of group j has linear predictor `alpha_j + offset[s, i]`.
#'
#' @param data Output of [hcond_data()].
#' @param offset S x N matrix of the fixed part of the linear predictor
#'   (draws by observations, original order), or a length-N vector.
#' @param mu,sigma Random-effect mean and SD, length S (or 1).
#' @param sigma_e Residual SD (gaussian family only), length S (or 1).
#' @param warm Optional S x J matrix of starting values; the result does not
#'   depend on it beyond the solver tolerance.
#' @param threads Number of threads (default `getOption("hcond.threads", 1)`).
#' @return A list. Its first six elements are S x J matrices (draws by
#'   groups, columns named by group level):
#'   \describe{
#'     \item{`m`}{conditional mode of alpha_j.}
#'     \item{`G`}{conditional precision at the mode.}
#'     \item{`s`}{conditional SD at the mode, `G^(-1/2)`.}
#'     \item{`pi`}{pooling factor `sigma^(-2) / G`: the share of the
#'       conditional precision contributed by the prior (1 when the group has
#'       no information, near 0 when its data dominate).}
#'     \item{`t3`}{third derivative of the log-likelihood at the mode (zero
#'       for the gaussian family); `abs(t3) * s^3` is the conditional's
#'       standardised skewness.}
#'     \item{`iters`}{Newton iterations used by each solve.}
#'   }
#'   and `nonconverged`, the number of solves that failed to converge.
#' @examples
#' set.seed(1)
#' grp <- rep(1:6, times = c(1, 1, 2, 4, 8, 20))     # six groups, sizes 1 to 20
#' N <- length(grp); S <- 40                         # observations, posterior draws
#' y <- rpois(N, exp(0.3 + rnorm(6, 0, 0.8)[grp]))
#' d <- hcond_data(y, grp, "poisson")
#' # simulated posterior draws: fixed part of the linear predictor (S x N)
#' # and random-effect SD (length S)
#' off <- matrix(rnorm(S, 0.3, 0.1), S, N)
#' sigma <- exp(rnorm(S, log(0.8), 0.2))
#' cm <- cond_mode(d, off, mu = 0, sigma = sigma)
#' colMeans(cm$pi)                    # pooling falls with group size
#' max(abs(cm$t3) * cm$s^3)           # largest standardised skewness
#' @export
cond_mode <- function(data, offset, mu, sigma, sigma_e = NULL, warm = NULL, threads = NULL) {
  a <- .hc_args(data, offset, mu, sigma, sigma_e)
  w <- if (is.null(warm)) numeric(0) else as.numeric(t(as.matrix(warm)))
  r <- hc_mode(data$y, data$trials, data$cst, data$starts, a$off, a$mu, a$sigma, a$se,
               data$family, w, .hc_threads(threads))
  G <- .as_SJ(r$G, data, a$S)
  list(m = .as_SJ(r$m, data, a$S), G = G, s = 1 / sqrt(G),
       pi = (1 / a$sigma^2) / G, t3 = .as_SJ(r$t3, data, a$S),
       iters = .as_SJ(r$iters, data, a$S), nonconverged = sum(!r$converged))
}

#' Group marginal likelihoods by adaptive Gauss-Hermite quadrature
#'
#' log Z_j(theta_s) = log of the integral over alpha_j of
#' prod_i p(y_ji | alpha_j + offset) N(alpha_j | mu_s, sigma_s^2), including
#' every normalising constant, by an n_quad-node Gauss-Hermite rule centred at
#' the conditional mode and scaled by the conditional SD there (the rule
#' rbloo uses; n_quad = 1 is the Laplace approximation).
#'
#' The default `method = "aghq"` reproduces rbloo's rule exactly. Its error
#' grows with the skewness of the conditional: with 15 nodes it is below
#' 1e-6 nats for near-Gaussian conditionals but reaches about 3e-3 for, e.g.,
#' a single Poisson zero under a prior SD of 4. `method = "adaptive"`
#' integrates by adaptive Gauss-Kronrod instead (relative error about 1e-12)
#' at several times the cost.
#'
#' @inheritParams cond_mode
#' @param n_quad Number of quadrature nodes for `method = "aghq"` (default 15).
#' @param method "aghq" (default) or "adaptive".
#' @return S x J matrix of log Z_j (nats), draws by groups, with columns
#'   named by group level. Attribute "nonconverged" counts failed mode
#'   solves (their entries are NaN).
#' @examples
#' set.seed(1)
#' grp <- rep(1:6, times = c(1, 1, 2, 4, 8, 20))     # six groups, sizes 1 to 20
#' N <- length(grp); S <- 40                         # observations, posterior draws
#' y <- rpois(N, exp(0.3 + rnorm(6, 0, 0.8)[grp]))
#' d <- hcond_data(y, grp, "poisson")
#' # simulated posterior draws: fixed part of the linear predictor (S x N)
#' # and random-effect SD (length S)
#' off <- matrix(rnorm(S, 0.3, 0.1), S, N)
#' sigma <- exp(rnorm(S, log(0.8), 0.2))
#' lz <- cond_log_marginal(d, off, mu = 0, sigma = sigma)
#' lz_acc <- cond_log_marginal(d, off, mu = 0, sigma = sigma, method = "adaptive")
#' max(abs(lz - lz_acc))              # 15-node rule against adaptive quadrature
#' @export
cond_log_marginal <- function(data, offset, mu, sigma, sigma_e = NULL, n_quad = 15L,
                              method = c("aghq", "adaptive"), threads = NULL) {
  method <- match.arg(method)
  a <- .hc_args(data, offset, mu, sigma, sigma_e)
  r <- hc_log_marginal(data$y, data$trials, data$cst, data$starts, a$off, a$mu, a$sigma,
                       a$se, data$family, as.integer(n_quad), method, .hc_threads(threads))
  out <- .as_SJ(r$logZ, data, a$S)
  attr(out, "nonconverged") <- sum(!r$converged)
  out
}

#' Rao-Blackwellised leave-one-out log predictive densities
#'
#' log p(y_i | y_(-i), theta_s) = log Z_j - log Z_(j,-i) for every draw and
#' observation, where y_(-i) is the data of observation i's group j without
#' observation i and Z_(j,-i) is their marginal likelihood. As in rbloo,
#' each fold reuses the whole-group quadrature nodes unless its leverage
#' w_i / G_j (maximised over draws) exceeds `lev_cut`, in which case
#' Z_(j,-i) gets its own rule.
#'
#' @inheritParams cond_log_marginal
#' @param lev_cut Leverage above which a fold is refitted (default 0.05).
#' @return S x N matrix (draws by observations, original observation
#'   order) of log predictive densities in nats. Attribute "refit_folds"
#'   gives the folds that received their own quadrature rule and
#'   "nonconverged" counts failed mode solves (their entries are NaN).
#' @examples
#' set.seed(1)
#' grp <- rep(1:6, times = c(1, 1, 2, 4, 8, 20))     # six groups, sizes 1 to 20
#' N <- length(grp); S <- 40                         # observations, posterior draws
#' y <- rpois(N, exp(0.3 + rnorm(6, 0, 0.8)[grp]))
#' d <- hcond_data(y, grp, "poisson")
#' # simulated posterior draws: fixed part of the linear predictor (S x N)
#' # and random-effect SD (length S)
#' off <- matrix(rnorm(S, 0.3, 0.1), S, N)
#' sigma <- exp(rnorm(S, log(0.8), 0.2))
#' lp <- cond_loo(d, off, mu = 0, sigma = sigma)
#' dim(lp)
#' # pointwise LOO log predictive density, averaging over draws
#' elpd_i <- log(colMeans(exp(lp)))
#' sum(elpd_i)
#' @export
cond_loo <- function(data, offset, mu, sigma, sigma_e = NULL, n_quad = 15L,
                     lev_cut = 0.05, threads = NULL) {
  a <- .hc_args(data, offset, mu, sigma, sigma_e)
  r <- hc_loo(data$y, data$trials, data$cst, data$starts, a$off, a$mu, a$sigma, a$se,
              data$family, as.integer(n_quad), as.numeric(lev_cut), .hc_threads(threads))
  lp <- t(matrix(r$lp, data$N, a$S))               # S x N, sorted order
  out <- matrix(NA_real_, a$S, data$N)
  out[, data$order] <- lp
  attr(out, "refit_folds") <- r$refit_folds
  attr(out, "nonconverged") <- r$nonconverged
  out
}

#' Conditional means, variances and exceedance probabilities
#'
#' Mean, variance and P(alpha_j > c) of alpha_j | theta_s, y_j.
#' `method = "adaptive"` takes all three from adaptive Gauss-Kronrod
#' quadrature with the thresholds as breakpoints, which stays accurate for
#' skewed conditionals. `method = "aghq"` takes the mean and variance from the
#' n_quad-node Gauss-Hermite rule (cheap; error up to about 1e-2 for strongly
#' skewed conditionals at 15 nodes). The default, `"auto"`, uses the
#' Gauss-Hermite rule when the conditional's standardised skewness
#' |t3| s^3 is below 0.05 (error about 1e-9) and the adaptive rule otherwise.
#' Exceedance probabilities always use the adaptive rule, because a step
#' function is integrated poorly by a Gauss-Hermite rule.
#'
#' @inheritParams cond_log_marginal
#' @param thresholds Numeric vector of thresholds c (may be empty).
#' @param method "auto" (default), "adaptive" or "aghq".
#' @return A list with S x J matrices (draws by groups) `mean` and `var`
#'   (conditional mean and variance of alpha_j), `m` and `G` (mode and
#'   precision, as in [cond_mode()]); an S x J x C array `exceed` of
#'   P(alpha_j > c) for the C thresholds (third dimension empty if there are
#'   none); and `nonconverged`, the number of failed mode solves.
#' @examples
#' set.seed(1)
#' grp <- rep(1:6, times = c(1, 1, 2, 4, 8, 20))     # six groups, sizes 1 to 20
#' N <- length(grp); S <- 40                         # observations, posterior draws
#' y <- rpois(N, exp(0.3 + rnorm(6, 0, 0.8)[grp]))
#' d <- hcond_data(y, grp, "poisson")
#' # simulated posterior draws: fixed part of the linear predictor (S x N)
#' # and random-effect SD (length S)
#' off <- matrix(rnorm(S, 0.3, 0.1), S, N)
#' sigma <- exp(rnorm(S, log(0.8), 0.2))
#' cs <- cond_summary(d, off, mu = 0, sigma = sigma, thresholds = 0)
#' colMeans(cs$mean)                  # posterior means of the random effects
#' colMeans(cs$exceed[, , 1])         # posterior P(alpha_j > 0)
#' @export
cond_summary <- function(data, offset, mu, sigma, sigma_e = NULL, thresholds = numeric(0),
                         method = c("auto", "adaptive", "aghq"), n_quad = 15L, threads = NULL) {
  method <- match.arg(method)
  a <- .hc_args(data, offset, mu, sigma, sigma_e)
  thr <- as.numeric(thresholds)
  r <- hc_summary(data$y, data$trials, data$cst, data$starts, a$off, a$mu, a$sigma, a$se,
                  data$family, thr, as.integer(n_quad), method, .hc_threads(threads))
  C <- length(thr)
  ex <- array(r$exceed, c(C, data$J, a$S))
  ex <- aperm(ex, c(3, 2, 1))
  dimnames(ex) <- list(NULL, data$group_levels, if (C) format(thr) else NULL)
  list(mean = .as_SJ(r$mean, data, a$S), var = .as_SJ(r$var, data, a$S),
       exceed = ex, m = .as_SJ(r$m, data, a$S), G = .as_SJ(r$G, data, a$S),
       nonconverged = sum(!r$converged))
}

#' Exact conditional draws of the random effects
#'
#' One draw of alpha_j from p(alpha_j | theta_s, y_j) per draw s and group j,
#' by adaptive rejection sampling. Deterministic given `seed` and independent
#' of `threads`: draw s uses its own random-number stream.
#'
#' @inheritParams cond_mode
#' @param seed Integer seed.
#' @return S x J matrix (draws by groups, columns named by group level):
#'   draw s of alpha_j from its conditional given draw s of the
#'   hyperparameters. Over draws, column j is a sample from the posterior of
#'   alpha_j.
#' @examples
#' set.seed(1)
#' grp <- rep(1:6, times = c(1, 1, 2, 4, 8, 20))     # six groups, sizes 1 to 20
#' N <- length(grp); S <- 40                         # observations, posterior draws
#' y <- rpois(N, exp(0.3 + rnorm(6, 0, 0.8)[grp]))
#' d <- hcond_data(y, grp, "poisson")
#' # simulated posterior draws: fixed part of the linear predictor (S x N)
#' # and random-effect SD (length S)
#' off <- matrix(rnorm(S, 0.3, 0.1), S, N)
#' sigma <- exp(rnorm(S, log(0.8), 0.2))
#' a <- cond_draw(d, off, mu = 0, sigma = sigma, seed = 2)
#' colMeans(a)
#' @export
cond_draw <- function(data, offset, mu, sigma, sigma_e = NULL, seed = 1L, threads = NULL) {
  a <- .hc_args(data, offset, mu, sigma, sigma_e)
  r <- hc_draw(data$y, data$trials, data$cst, data$starts, a$off, a$mu, a$sigma, a$se,
               data$family, as.numeric(seed), .hc_threads(threads))
  .as_SJ(r$alpha, data, a$S)
}
