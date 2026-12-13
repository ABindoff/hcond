## Agreement between hcond and rbloo's R quadrature engine, plus timings.
##
## Usage: Rscript validate_against_rbloo.R <path to rbloo/R>
## Sources rbloo's quadrature.R and rb_loo.R (for .llk) and compares, per
## family, rbloo's .agq1 log marginal and .rb_group_agq1 leave-one-out
## predictive against hcond's cond_log_marginal and cond_loo, over S draws and
## J groups with mixed group sizes. The random effect in rbloo is centred at
## zero with the intercept in the offset, so hcond is called with mu = 0.
## Then times both engines on a J = 100, N = 10^4 logistic problem.

suppressMessages(library(hcond))
args <- commandArgs(trailingOnly = TRUE)
rb_dir <- if (length(args)) args[1] else "../fibr_sbc/R"
env <- new.env()
sys.source(file.path(rb_dir, "quadrature.R"), envir = env)
rb_src <- readLines(file.path(rb_dir, "rb_loo.R"))
llk_start <- grep("^\\.llk <- function", rb_src)
eval(parse(text = rb_src[llk_start:(llk_start + 5L)]), envir = env)

sim <- function(family, J, n_j, S, seed) {
  set.seed(seed)
  g <- rep(seq_len(J), n_j); N <- length(g)
  x <- stats::rnorm(N)
  a <- stats::rnorm(J, 0, 1.2)
  trials <- if (family == "binomial") sample(1:15, N, TRUE) else NULL
  eta <- 0.3 + 0.6 * x + a[g]
  y <- switch(family,
    bernoulli = stats::rbinom(N, 1, stats::plogis(eta)),
    binomial  = stats::rbinom(N, trials, stats::plogis(eta)),
    poisson   = stats::rpois(N, exp(eta)))
  b0 <- stats::rnorm(S, 0.3, 0.1); b1 <- stats::rnorm(S, 0.6, 0.05)
  list(y = y, g = g, trials = trials, sigu = exp(stats::rnorm(S, log(1.2), 0.15)),
       etaF = outer(b0, rep(1, N)) + outer(b1, x))
}

cat("== Agreement with rbloo (15-node AGHQ, lev_cut 0.05) ==\n")
rows <- list()
for (fam in c("bernoulli", "binomial", "poisson")) {
  dat <- sim(fam, J = 12, n_j = rep(c(1, 3, 10, 60), 3), S = 200, seed = 1)
  d <- hcond_data(dat$y, dat$g, fam, trials = dat$trials)
  rule <- env$.gh_rule(15L)
  lz_h <- cond_log_marginal(d, dat$etaF, 0, dat$sigu)
  lp_h <- cond_loo(d, dat$etaF, 0, dat$sigu)
  e_lz <- 0; e_lp <- 0
  for (j in unique(dat$g)) {
    idx <- which(dat$g == j)
    tr <- if (is.null(dat$trials)) NULL else dat$trials[idx]
    lz_r <- env$.agq1(dat$y[idx], dat$etaF[, idx, drop = FALSE], dat$sigu, fam, tr, rule)$logZ
    e_lz <- max(e_lz, abs(lz_r - lz_h[, j]))
    lp_r <- env$.rb_group_agq1(dat$y[idx], dat$etaF[, idx, drop = FALSE], dat$sigu, fam, tr, rule)
    e_lp <- max(e_lp, abs(lp_r - lp_h[, idx]))
  }
  rows[[fam]] <- data.frame(family = fam, max_abs_diff_logZ = e_lz, max_abs_diff_loo = e_lp,
                            refit_folds = attr(lp_h, "refit_folds"))
}
print(do.call(rbind, rows), row.names = FALSE, digits = 3)

cat("\n== Timing: J = 100, N = 10^4 logistic, S = 1000 draws ==\n")
dat <- sim("bernoulli", J = 100, n_j = rep(c(4, 196), 50), S = 1000, seed = 2)
d <- hcond_data(dat$y, dat$g, "bernoulli")
tm <- function(expr) as.numeric(system.time(expr)[["elapsed"]])
t_rb <- tm(for (j in unique(dat$g)) {
  idx <- which(dat$g == j)
  env$.rb_group_agq1(dat$y[idx], dat$etaF[, idx, drop = FALSE], dat$sigu, "bernoulli", NULL,
                     env$.gh_rule(15L))
})
thr <- max(1L, parallel::detectCores())
tab <- data.frame(
  task = c("RB-LOO, rbloo R engine", "RB-LOO, hcond 1 thread", sprintf("RB-LOO, hcond %d threads", thr),
           "log marginal (AGHQ), hcond 1 thread", "summary mean/var (auto), hcond 1 thread",
           "summary + exceedance (adaptive), hcond 1 thread",
           "exact draws, hcond 1 thread"),
  seconds = c(t_rb,
              tm(cond_loo(d, dat$etaF, 0, dat$sigu, threads = 1)),
              tm(cond_loo(d, dat$etaF, 0, dat$sigu, threads = thr)),
              tm(cond_log_marginal(d, dat$etaF, 0, dat$sigu, threads = 1)),
              tm(cond_summary(d, dat$etaF, 0, dat$sigu, threads = 1)),
              tm(cond_summary(d, dat$etaF, 0, dat$sigu, thresholds = 0, threads = 1)),
              tm(cond_draw(d, dat$etaF, 0, dat$sigu, seed = 1, threads = 1))))
tab$seconds <- signif(tab$seconds, 3)
print(tab, row.names = FALSE)
cat("\n"); print(sessionInfo()$R.version$version.string)
