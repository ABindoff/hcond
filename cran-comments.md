## Submission

This is a new submission.

hcond is the shared numerical backend for the 'rbloo' package (to be
submitted after hcond) and for 'fibr'.

## Test environments

* Local: Windows 11, R 4.6.1, Rtools45, cargo/rustc 1.95.0.
  `R CMD check --as-cran` with `CARGO_NET_OFFLINE=true`.
* win-builder: R-devel. <RESULT PENDING>
* R-hub v2 (GitHub Actions), all R-devel: Linux (gcc), Ubuntu (clang),
  macOS arm64, Windows (rustc 1.100.1): Status OK on each.

## R CMD check results

0 errors | 0 warnings | 1 note

* checking CRAN incoming feasibility ... NOTE
  New submission

  This is the package's first submission.

## Rust

The package compiles Rust code with 'cargo', following CRAN's policy for
Rust packages:

* All crate dependencies are vendored in `src/rust/vendor.tar.xz` (1.2 MB)
  and the build runs `cargo build --offline -j 2`. No network access is
  needed.
* `cargo` and `rustc` versions are printed at install time
  (`tools/msrv.R`); the minimum supported Rust version (1.80) is declared in
  `SystemRequirements` and `src/rust/Cargo.toml`, and installation stops
  with a clear message if the installed `rustc` is older.
* `CARGO_HOME` is set to a temporary directory during the build and
  removed afterwards, so nothing is written to the user's home directory.
* The authors and licences of the vendored crates are listed in
  `inst/AUTHORS` and acknowledged in `Authors@R` (role `cph`) and the
  `Copyright` field.
* Examples and tests use at most 2 threads; the default is 1.
