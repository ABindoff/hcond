# Phase 1 tests (PLAN_conditional_engine.md, Section 5.4).

fams <- c("bernoulli", "binomial", "poisson")

test_that("mode and curvature match an independent root-finder on 1000 configurations", {
  set.seed(1)
  worst_m <- 0; worst_G <- 0; nonconv <- 0
  for (r in 1:1000) {
    fam <- sample(fams, 1)
    n_j <- sample(c(1L, 2L, 5L, 50L, 2000L), 1, prob = c(.25, .2, .25, .2, .1))
    sigma <- exp(stats::runif(1, log(0.01), log(20)))
    mu <- stats::rnorm(1, 0, 2)
    ext <- sample(list(NULL, "zeros", "ones"), 1, prob = c(.7, .15, .15))[[1]]
    g <- rand_group(fam, n_j, mu, 1.5, ext)
    d <- hcond_data(g$y, rep(1, n_j), fam, trials = g$n)
    res <- cond_mode(d, g$off, mu, sigma)
    nonconv <- nonconv + res$nonconverged
    m_ref <- mode_ref(g$y, g$off, mu, sigma, fam, g$n)
    G_ref <- prec_ref(m_ref, g$off, sigma, fam, g$n)
    worst_m <- max(worst_m, abs(res$m[1, 1] - m_ref) * sqrt(G_ref))
    worst_G <- max(worst_G, abs(res$G[1, 1] - G_ref) / G_ref)
  }
  message(sprintf("mode: worst |m - m_ref| / s = %.2e, worst rel. error in G = %.2e", worst_m, worst_G))
  expect_equal(nonconv, 0)
  expect_lt(worst_m, 1e-8)
  expect_lt(worst_G, 1e-8)
})

test_that("mode does not depend on the warm start", {
  set.seed(2)
  for (fam in fams) {
    gs <- lapply(1:20, function(j) rand_group(fam, sample(c(1, 5, 200), 1), 0, 2))
    y <- unlist(lapply(gs, `[[`, "y")); off <- unlist(lapply(gs, `[[`, "off"))
    n <- unlist(lapply(gs, `[[`, "n")); grp <- rep(1:20, vapply(gs, function(g) length(g$y), 1))
    d <- hcond_data(y, grp, fam, trials = n)
    a <- cond_mode(d, off, mu = 0.3, sigma = 1.7)
    for (k in 1:10) {
      b <- cond_mode(d, off, mu = 0.3, sigma = 1.7, warm = matrix(stats::rnorm(20, 0, 30), 1))
      expect_lt(max(abs(a$m - b$m) / a$s), 1e-9)
    }
  }
})

# The 15-node AGHQ rule (rbloo's) is accurate when the conditional is near
# Gaussian and degrades with skewness. Its error is reported over all cases,
# asserted below 1e-6 where the standardised skewness |t3| s^3 is below 0.05,
# and the adaptive method is asserted to 1e-8 everywhere.
test_that("log marginal matches stats::integrate", {
  set.seed(3)
  worst_all <- 0; worst_cfg <- NULL; worst_low <- 0; worst_adapt <- 0; n_low <- 0
  for (r in 1:150) {
    fam <- sample(fams, 1)
    n_j <- sample(c(1L, 3L, 10L, 50L), 1)
    sigma <- exp(stats::runif(1, log(0.3), log(3)))
    g <- rand_group(fam, n_j, 0, 1)
    d <- hcond_data(g$y, rep(1, n_j), fam, trials = g$n)
    ref <- logZ_ref(g$y, g$off, 0.2, sigma, fam, g$n)
    e15 <- abs(cond_log_marginal(d, g$off, 0.2, sigma)[1, 1] - ref)
    ead <- abs(cond_log_marginal(d, g$off, 0.2, sigma, method = "adaptive")[1, 1] - ref)
    md <- cond_mode(d, g$off, 0.2, sigma)
    skew <- abs(md$t3[1, 1]) * md$s[1, 1]^3
    if (e15 > worst_all) { worst_all <- e15; worst_cfg <- c(fam, n_j, signif(sigma, 3), signif(skew, 2)) }
    if (skew < 0.05) { worst_low <- max(worst_low, e15); n_low <- n_low + 1 }
    worst_adapt <- max(worst_adapt, ead)
  }
  message(sprintf(paste("log marginal: 15-node AGHQ worst |error| %.1e overall (family, n_j, sigma, skew = %s),",
                        "%.1e over the %d cases with skew < 0.05; adaptive worst %.1e"),
                  worst_all, paste(worst_cfg, collapse = ", "), worst_low, n_low, worst_adapt))
  expect_gt(n_low, 30)
  expect_lt(worst_low, 1e-6)
  expect_lt(worst_adapt, 1e-8)
})

test_that("Gaussian family matches the closed form", {
  set.seed(4)
  for (r in 1:50) {
    n_j <- sample(c(1, 4, 30), 1); sigma <- exp(stats::runif(1, -1, 1)); se <- exp(stats::runif(1, -1, 1))
    mu <- stats::rnorm(1); off <- stats::rnorm(n_j); y <- stats::rnorm(n_j, mu + off, 1)
    d <- hcond_data(y, rep(1, n_j), "gaussian")
    G <- 1 / sigma^2 + n_j / se^2
    m <- (mu / sigma^2 + sum(y - off) / se^2) / G
    V <- diag(se^2, n_j) + sigma^2
    r_ <- y - off - mu
    logZ <- -0.5 * (n_j * log(2 * pi) + as.numeric(determinant(V)$modulus) +
                      sum(r_ * solve(V, r_)))
    md <- cond_mode(d, off, mu, sigma, sigma_e = se)
    expect_lt(abs(md$m[1, 1] - m), 1e-10)
    expect_lt(abs(md$G[1, 1] - G) / G, 1e-10)
    expect_lt(abs(cond_log_marginal(d, off, mu, sigma, sigma_e = se)[1, 1] - logZ), 1e-10)
    cs <- cond_summary(d, off, mu, sigma, sigma_e = se, thresholds = c(m - 1 / sqrt(G), m + 0.3))
    expect_lt(abs(cs$mean[1, 1] - m), 1e-10)
    expect_lt(abs(cs$var[1, 1] - 1 / G) * G, 1e-10)
    expect_lt(max(abs(cs$exceed[1, 1, ] -
                        stats::pnorm(c(m - 1 / sqrt(G), m + 0.3), m, 1 / sqrt(G), lower.tail = FALSE))), 1e-10)
  }
})

test_that("conditional mean, variance and exceedance match numerical integration", {
  set.seed(5)
  worst <- c(mean = 0, var = 0, exceed = 0); worst_auto <- 0
  for (r in 1:60) {
    fam <- sample(fams, 1)
    n_j <- sample(c(1L, 3L, 20L), 1)
    sigma <- exp(stats::runif(1, log(0.3), log(4)))
    g <- rand_group(fam, n_j, 0, 1.5)
    d <- hcond_data(g$y, rep(1, n_j), fam, trials = g$n)
    thr <- c(-1, 0, 0.5, 2)
    cs <- cond_summary(d, g$off, 0, sigma, thresholds = thr, method = "adaptive")
    ref <- moments_ref(g$y, g$off, 0, sigma, fam, thr, g$n)
    ca <- cond_summary(d, g$off, 0, sigma, method = "auto")
    worst_auto <- max(worst_auto, abs(ca$mean[1, 1] - ref$mean), abs(ca$var[1, 1] - ref$var))
    worst <- pmax(worst, c(abs(cs$mean[1, 1] - ref$mean), abs(cs$var[1, 1] - ref$var),
                           max(abs(cs$exceed[1, 1, ] - ref$exceed))))
  }
  message(sprintf("summary (adaptive): worst abs errors mean %.1e, var %.1e, exceedance %.1e",
                  worst[1], worst[2], worst[3]))
  expect_lt(worst[["mean"]], 1e-8)
  expect_lt(worst[["var"]], 1e-8)
  expect_lt(worst[["exceed"]], 1e-8)
  message(sprintf("summary (auto, no thresholds): worst abs error in mean/var %.1e", worst_auto))
  expect_lt(worst_auto, 1e-6)
})

test_that("exact draws follow the conditional (simultaneous DKW band) and match its moments", {
  set.seed(6)
  cfgs <- list(
    list(fam = "bernoulli", y = c(1, 0, 1), off = c(0.3, -0.2, 0.1), mu = 0, sigma = 3, n = 1),
    list(fam = "bernoulli", y = rep(0, 40), off = rep(0, 40), mu = 0, sigma = 5, n = 1),
    list(fam = "poisson", y = c(0, 0), off = c(0, 0.5), mu = 1, sigma = 2, n = 1),
    list(fam = "binomial", y = c(19, 20), off = c(0, 0), mu = 0, sigma = 1, n = 20),
    list(fam = "poisson", y = c(40, 55, 61), off = c(0, 0, 0), mu = 0, sigma = 0.5, n = 1))
  S <- 1e5
  band <- sqrt(log(2 / 0.001) / (2 * S))          # DKW, simultaneous, alpha = 0.001
  for (cf in cfgs) {
    n_j <- length(cf$y)
    d <- hcond_data(cf$y, rep(1, n_j), cf$fam, trials = cf$n)
    x <- cond_draw(d, matrix(cf$off, S, n_j, byrow = TRUE), cf$mu, cf$sigma, seed = 11, threads = 2)[, 1]
    expect_true(all(is.finite(x)))
    # reference CDF on a fine grid by integrate, interpolated
    m <- mode_ref(cf$y, cf$off, cf$mu, cf$sigma, cf$fam, cf$n)
    lm <- logq_ref(m, cf$y, cf$off, cf$mu, cf$sigma, cf$fam, cf$n)
    f <- function(a) exp(logq_ref(a, cf$y, cf$off, cf$mu, cf$sigma, cf$fam, cf$n) - lm)
    grid <- seq(min(x), max(x), length.out = 1500)
    pieces <- vapply(seq_len(length(grid) - 1), function(k)
      stats::integrate(f, grid[k], grid[k + 1], rel.tol = 1e-10)$value, numeric(1))
    tail_lo <- stats::integrate(f, -Inf, grid[1], rel.tol = 1e-10)$value
    tail_hi <- stats::integrate(f, grid[length(grid)], Inf, rel.tol = 1e-10)$value
    cdf <- (tail_lo + c(0, cumsum(pieces))) / (tail_lo + sum(pieces) + tail_hi)
    xs <- sort(x)
    Fx <- stats::approx(grid, cdf, xs, rule = 2)$y
    D <- max(pmax(abs(seq_len(S) / S - Fx), abs((seq_len(S) - 1) / S - Fx)))
    expect_lt(D, band)
    cs <- cond_summary(d, cf$off, cf$mu, cf$sigma)
    v <- stats::var(x)
    expect_lt(abs(mean(x) - cs$mean[1, 1]) / sqrt(v / S), 5)
    m4 <- mean((x - mean(x))^4)
    expect_lt(abs(v - cs$var[1, 1]) / sqrt((m4 - v^2) / S), 5)
  }
})

test_that("results are identical with 1 and 2 threads", {
  set.seed(7)
  J <- 30; n_j <- sample(c(1, 4, 50), J, replace = TRUE); grp <- rep(seq_len(J), n_j)
  N <- length(grp); S <- 40
  y <- stats::rbinom(N, 1, 0.4)
  d <- hcond_data(y, grp, "bernoulli")
  off <- matrix(stats::rnorm(S * N, 0, 0.5), S, N)
  mu <- stats::rnorm(S, 0, 0.3); sigma <- exp(stats::rnorm(S, 0, 0.3))
  expect_identical(cond_draw(d, off, mu, sigma, seed = 3, threads = 1),
                   cond_draw(d, off, mu, sigma, seed = 3, threads = 2))
  expect_identical(cond_loo(d, off, mu, sigma, threads = 1),
                   cond_loo(d, off, mu, sigma, threads = 2))
  expect_identical(cond_summary(d, off, mu, sigma, thresholds = 0, threads = 1),
                   cond_summary(d, off, mu, sigma, thresholds = 0, threads = 2))
  expect_identical(cond_mode(d, off, mu, sigma, threads = 1),
                   cond_mode(d, off, mu, sigma, threads = 2))
  expect_false(identical(cond_draw(d, off, mu, sigma, seed = 3), cond_draw(d, off, mu, sigma, seed = 4)))
})

test_that("leave-one-out is exact for single-observation groups and agrees with refitting", {
  set.seed(8)
  # n_j = 1: Z_{j \ i} = 1, so log p(y_i | rest) = log Z_j
  d1 <- hcond_data(c(1, 0), c(1, 2), "bernoulli")
  expect_equal(cond_loo(d1, c(0.2, -0.1), 0, 1.3),
               cond_log_marginal(d1, c(0.2, -0.1), 0, 1.3)[, c(1, 2), drop = FALSE],
               ignore_attr = TRUE, tolerance = 1e-12)
  # lev_cut = -1 forces a refit of every fold: log Z_j - log Z_{j \ i}
  g <- rand_group("poisson", 6, 0, 1)
  d <- hcond_data(g$y, rep(1, 6), "poisson")
  lp <- cond_loo(d, g$off, 0.1, 0.9, lev_cut = -1)
  for (i in 1:6) {
    ref <- logZ_ref(g$y, g$off, 0.1, 0.9, "poisson") - logZ_ref(g$y[-i], g$off[-i], 0.1, 0.9, "poisson")
    expect_lt(abs(lp[1, i] - ref), 1e-6)
  }
})

test_that("input validation gives informative errors", {
  expect_error(hcond_data(c(0, 2), c(1, 1), "bernoulli"), "0 or 1")
  expect_error(hcond_data(c(1, 2), c(1, 1), "binomial"), "trials")
  d <- hcond_data(c(0, 1), c(1, 1), "bernoulli")
  expect_error(cond_mode(d, c(0, 0), 0, -1), "sigma")
  expect_error(cond_mode(hcond_data(1, 1, "gaussian"), 0, 0, 1), "sigma_e")
})
