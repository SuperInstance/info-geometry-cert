# CONTRACT — info-geometry-cert

## Guarantees
- Geodesics hit endpoints exactly (to 1e-12) and stay on the simplex.
- `project_mflat` returns p with ‖Ap−b‖∞ = cert.constraint_residual;
  `cert.ok(tol)` is the claim, checkable by the caller.
- Pythagorean identity holds for the returned projection against any
  feasible r, residual via `pythagorean_residual`.
- `project_eflat` matches moments Bᵀp = Bᵀq to certificate residual.
- Singular/dependent constraint systems return `Error`, never a
  pseudo-solution.

## Non-guarantees
- Categorical simplex only; interior points for log coordinates.
- f64 residuals, not exact proofs.

## Invariants
- Every returned distribution sums to 1 within 1e-12.
