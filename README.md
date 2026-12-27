# info-geometry-cert

Information geometry of the probability simplex with **certificates**:
dual e/m geodesics, α-connections, Bregman divergences/projections,
natural gradient — each returning the residual that proves the theorem
applied, instead of asserting it in prose.

SCOUTING gap #3 (2026-12-27): `amari-info-geom` is active and broad; the
narrow gap was validated dual-flat structure with numeric certificates.
That is exactly this crate's scope — simplex only, certificates first.

## The idea

The simplex carries two flat structures: m (mixture coordinates η = p) and
e (natural parameters θ = log p). KL is the Bregman divergence of negative
entropy and obeys a Pythagorean theorem under projection; the Fisher
metric F = diag(p) − ppᵀ makes the natural gradient parameterization-
invariant, which is why it converges in a few steps on ill-conditioned
rare-category targets where GD/Adam crawl (measured in the proving
ground).

## What's inside

- `kl`, `js_divergence`, `fisher_rao`, `alpha_divergence`, `entropy`.
- `m_geodesic`, `e_geodesic`, `alpha_geodesic` (α=−1 m, α=+1 e).
- `bregman` for neg-entropy / quadratic / log-barrier generators.
- Dual coordinates: `softmax` (θ→η), `log_coords` (η→θ), `log_partition`,
  `fisher`.
- `project_mflat` (min KL(p‖q), Ap=b; Newton + certificate +
  `pythagorean_residual` check), `project_eflat` (log-linear family,
  moment-matching certificate).
- `natural_gradient`, `fit_natural` vs `fit_gd` / `fit_adam` baselines.

## Not this? Look next

- Broad manifold library, many families → `amari-info-geom`.
- Entropy/divergence *estimation* from samples → `entropy-estimators`.
- Wasserstein geometry → `sinkhorn-certified`.
- Belief updates with stopping rules → this + `anytime-valid`.

## Goes with

`entropy-estimators`, `sinkhorn-certified`, `anytime-valid`,
`partial-identification-lp` (honest sets, geometric or identified).

## Limits (honest)

- Simplex/categorical only. No Gaussian/manifold families.
- Projections need interior q and independent constraint rows; singular
  systems error rather than pseudo-solve.
- Certificates are numeric residuals (f64), not formal proofs.

## Help improve

Gaussian family with the same certificate discipline; α-projection pairs;
natural-gradient trust region with KL step certificate. A fixture where a
residual is large but the answer looks right is gold.

## Proving ground

`cargo run --release --example proving_ground` — natural vs Adam vs GD
iteration counts to KL<1e-10 on a target spanning 4 orders of magnitude,
projection residuals, checksum for Thor/ProArt comparison.

MIT. Zero dependencies.
