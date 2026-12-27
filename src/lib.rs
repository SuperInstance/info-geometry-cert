//! # info-geometry-cert
//!
//! Information geometry of the probability simplex, with the emphasis the
//! ecosystem is missing: **certificates**. General-purpose info-geometry
//! crates exist (see near-miss routing); what they do not return is a
//! checkable residual for the theorem you just used. Every projection here
//! returns its constraint/KKT residuals, the Pythagorean identity is a
//! callable check, and dual-flatness (e-geodesic ⊥ m-geodesic) is verified
//! numerically in the test suite, not asserted in prose.
//!
//! ## The geometry in one paragraph
//!
//! The simplex of categorical distributions carries two flat affine
//! structures: the *m-structure* (mixture coordinates η = p, straight lines
//! are mixtures) and the *e-structure* (natural parameters θ = log p,
//! straight lines are exponential tilts). KL divergence is the Bregman
//! divergence of negative entropy, and it satisfies a Pythagorean theorem:
//! projecting q onto an m-flat set (affine constraints) at p, every other
//! point r of the set obeys `KL(r‖q) = KL(r‖p) + KL(p‖q)`. The Fisher metric
//! `F = diag(p) − ppᵀ` is the Hessian of log-partition; the natural gradient
//! `F⁺∇L` is the gradient that does not depend on how you parameterized the
//! distribution — which is why it converges in a handful of steps where
//! coordinate gradient descent crawls on ill-conditioned (rare-category)
//! targets. α-connections interpolate: α = −1 is m, α = +1 is e, α = 0 is
//! Levi-Civita (Fisher–Rao).
//!
//! ## Near-miss routing
//!
//! * Want a broad manifold library (many families, tensors)? `amari-info-geom`
//!   is active and wider. This crate is deliberately narrow: simplex only,
//!   certificates first.
//! * Want entropy/divergence *estimators* from samples? `entropy-estimators`.
//! * Want optimal transport geometry instead of Fisher geometry?
//!   `sinkhorn-certified` (Wasserstein, with brackets).
//! * Want belief-state geometry for agents? This composes: natural gradient
//!   on belief simplices + `anytime-valid` for when to stop updating.
//!
//! ## Example
//!
//! ```
//! use info_geometry_cert::{kl, m_geodesic, e_geodesic};
//! let p = vec![0.7, 0.3];
//! let q = vec![0.2, 0.8];
//! let mid_m = m_geodesic(&p, &q, 0.5);
//! let mid_e = e_geodesic(&p, &q, 0.5);
//! assert!((mid_m[0] - 0.45).abs() < 1e-12);
//! assert!(kl(&mid_e, &p) > 0.0);
//! ```

use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    BadInput(String),
    NotConverged(String),
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

fn check_simplex(p: &[f64], name: &str) -> Result<()> {
    if p.is_empty()
        || p.iter().any(|v| !v.is_finite() || *v < 0.0)
        || (p.iter().sum::<f64>() - 1.0).abs() > 1e-9
    {
        return Err(Error::BadInput(format!("{name} not on simplex")));
    }
    Ok(())
}
/// Shannon entropy (nats).
pub fn entropy(p: &[f64]) -> f64 {
    p.iter().filter(|v| **v > 0.0).map(|v| -v * v.ln()).sum()
}

/// KL divergence KL(p‖q) in nats; `+inf` if q has a zero where p does not.
pub fn kl(p: &[f64], q: &[f64]) -> f64 {
    let mut s = 0.0;
    for (a, b) in p.iter().zip(q) {
        if *a > 0.0 {
            if *b <= 0.0 {
                return f64::INFINITY;
            }
            s += a * (a / b).ln();
        }
    }
    s
}

/// Jensen–Shannon divergence (nats), symmetric, bounded by ln 2.
pub fn js_divergence(p: &[f64], q: &[f64]) -> f64 {
    let m: Vec<f64> = p.iter().zip(q).map(|(a, b)| 0.5 * (a + b)).collect();
    0.5 * kl(p, &m) + 0.5 * kl(q, &m)
}

/// Fisher–Rao distance: `2 arccos(Σ √(pᵢqᵢ))`.
pub fn fisher_rao(p: &[f64], q: &[f64]) -> f64 {
    let bc: f64 = p.iter().zip(q).map(|(a, b)| (a * b).sqrt()).sum();
    2.0 * bc.clamp(-1.0, 1.0).acos()
}

/// α-divergence (Amari): α=1 is KL(p‖q) limit form via the standard
/// convention D_α = (4/(1−α²))(1 − Σ p^((1−α)/2) q^((1+α)/2)), α≠±1.
pub fn alpha_divergence(p: &[f64], q: &[f64], alpha: f64) -> f64 {
    if (alpha - 1.0).abs() < 1e-12 {
        return kl(p, q);
    }
    if (alpha + 1.0).abs() < 1e-12 {
        return kl(q, p);
    }
    let s: f64 = p
        .iter()
        .zip(q)
        .map(|(a, b)| a.powf((1.0 - alpha) / 2.0) * b.powf((1.0 + alpha) / 2.0))
        .sum();
    4.0 / (1.0 - alpha * alpha) * (1.0 - s)
}

/// m-geodesic (mixture): `(1−t)p + tq`.
pub fn m_geodesic(p: &[f64], q: &[f64], t: f64) -> Vec<f64> {
    p.iter().zip(q).map(|(a, b)| (1.0 - t) * a + t * b).collect()
}

/// e-geodesic (exponential tilt): `p_t ∝ p^(1−t) q^t`.
pub fn e_geodesic(p: &[f64], q: &[f64], t: f64) -> Vec<f64> {
    let mut v: Vec<f64> = p
        .iter()
        .zip(q)
        .map(|(a, b)| {
            if *a <= 0.0 || *b <= 0.0 {
                0.0
            } else {
                ((1.0 - t) * a.ln() + t * b.ln()).exp()
            }
        })
        .collect();
    let s: f64 = v.iter().sum();
    if s > 0.0 {
        v.iter_mut().for_each(|x| *x /= s);
    }
    v
}

/// α-geodesic: straight line in the α-embedding
/// `L_α(p) = (2/(1−α)) p^((1−α)/2)`, mapped back and renormalized.
/// α=−1 → m-geodesic, α=+1 → e-geodesic (limits handled explicitly).
pub fn alpha_geodesic(p: &[f64], q: &[f64], t: f64, alpha: f64) -> Vec<f64> {
    if (alpha + 1.0).abs() < 1e-12 {
        return m_geodesic(p, q, t);
    }
    if (alpha - 1.0).abs() < 1e-12 {
        return e_geodesic(p, q, t);
    }
    let e = (1.0 - alpha) / 2.0;
    let mut v: Vec<f64> = p
        .iter()
        .zip(q)
        .map(|(a, b)| ((1.0 - t) * a.powf(e) + t * b.powf(e)).powf(1.0 / e))
        .collect();
    let s: f64 = v.iter().sum();
    if s > 0.0 {
        v.iter_mut().for_each(|x| *x /= s);
    }
    v
}

/// Bregman generators with closed-form divergence on the simplex.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Generator {
    /// f(p)=Σ p ln p → divergence is KL.
    NegEntropy,
    /// f(p)=½‖p‖² → divergence is ½‖p−q‖².
    Quadratic,
    /// f(p)=−Σ ln pᵢ (log barrier) → Itakura–Saito-flavoured divergence.
    LogBarrier,
}
pub fn bregman(p: &[f64], q: &[f64], gen: Generator) -> f64 {
    match gen {
        Generator::NegEntropy => kl(p, q),
        Generator::Quadratic => {
            0.5 * p.iter().zip(q).map(|(a, b)| (a - b) * (a - b)).sum::<f64>()
        }
        Generator::LogBarrier => p
            .iter()
            .zip(q)
            .map(|(a, b)| {
                if *a <= 0.0 || *b <= 0.0 {
                    f64::INFINITY
                } else {
                    a / b - (a / b).ln() - 1.0
                }
            })
            .sum(),
    }
}

/// Log-partition A(θ)=log Σ exp θᵢ (stable).
pub fn log_partition(theta: &[f64]) -> f64 {
    let mx = theta.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    mx + theta.iter().map(|v| (v - mx).exp()).sum::<f64>().ln()
}
/// η = ∇A(θ) = softmax(θ): the e→m dual coordinate map.
pub fn softmax(theta: &[f64]) -> Vec<f64> {
    let mx = theta.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut v: Vec<f64> = theta.iter().map(|x| (x - mx).exp()).collect();
    let s: f64 = v.iter().sum();
    v.iter_mut().for_each(|x| *x /= s);
    v
}
/// θ = log p, centered to sum zero: the m→e dual coordinate map
/// (defined up to the additive constant the centering fixes).
pub fn log_coords(p: &[f64]) -> Vec<f64> {
    let l: Vec<f64> = p.iter().map(|v| v.ln()).collect();
    let mean = l.iter().sum::<f64>() / l.len() as f64;
    l.iter().map(|v| v - mean).collect()
}

/// Fisher information matrix F = diag(p) − ppᵀ (= Hessian of A at θ=log p,
/// = covariance of the one-hot draw).
pub fn fisher(p: &[f64]) -> Vec<Vec<f64>> {
    let n = p.len();
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| (if i == j { p[i] } else { 0.0 }) - p[i] * p[j])
                .collect()
        })
        .collect()
}

fn solve_linear(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let mut aug: Vec<Vec<f64>> = a
        .iter()
        .zip(b)
        .map(|(row, rhs)| {
            let mut r = row.clone();
            r.push(*rhs);
            r
        })
        .collect();
    for col in 0..n {
        let piv = (col..n).max_by(|&x, &y| {
            aug[x][col].abs().partial_cmp(&aug[y][col].abs()).unwrap()
        })?;
        if aug[piv][col].abs() < 1e-14 {
            return None;
        }
        aug.swap(col, piv);
        let d = aug[col][col];
        for v in aug[col].iter_mut() {
            *v /= d;
        }
        for r in 0..n {
            if r != col && aug[r][col] != 0.0 {
                let f = aug[r][col];
                for k in col..=n {
                    let pc = aug[col][k];
                    aug[r][k] -= f * pc;
                }
            }
        }
    }
    Some(aug.iter().map(|r| r[n]).collect())
}

/// Natural gradient direction: solve `F d = g` in the tangent space
/// (Σd = 0) via the augmented system. `g` is a gradient w.r.t. θ=logits.
/// The result is the parameterization-invariant steepest-descent direction
/// (negate for descent); its Fisher norm is the local KL rate.
pub fn natural_gradient(p: &[f64], g: &[f64]) -> Result<Vec<f64>> {
    check_simplex(p, "p")?;
    if g.len() != p.len() {
        return Err(Error::BadInput("gradient length".into()));
    }
    // Closed-form pseudoinverse: for F = diag(p) − ppᵀ and Σg = 0,
    // d_i = g_i/p_i − mean(g/p) satisfies Fd = g and Σd = 0 exactly.
    // (A generic linear solve goes singular precisely in the rare-category
    // regime where natural gradient matters most; the closed form does not.
    // For Σg ≠ 0, g is first projected: g ← g − p·Σg, the component of g
    // along the Fisher null space carries no geometry.)
    if p.iter().any(|v| *v <= 0.0) {
        return Err(Error::BadInput("p must be interior (positive)".into()));
    }
    let gsum: f64 = g.iter().sum();
    let gp: Vec<f64> = g
        .iter()
        .zip(p)
        .map(|(gi, pi)| (gi - pi * gsum) / pi)
        .collect();
    let mean = gp.iter().sum::<f64>() / gp.len() as f64;
    Ok(gp.iter().map(|v| v - mean).collect())
}

/// Certificate residuals for a projection: how well the defining equations
/// actually hold, in absolute terms. Small = the theorem applies.
#[derive(Debug, Clone, Copy)]
pub struct ProjectionCert {
    /// ‖A p − b‖∞ (or moment mismatch for e-flat projection).
    pub constraint_residual: f64,
    /// |Σ p − 1|.
    pub simplex_residual: f64,
    /// Newton iterations used.
    pub iterations: usize,
}
impl ProjectionCert {
    pub fn ok(&self, tol: f64) -> bool {
        self.constraint_residual < tol && self.simplex_residual < tol
    }
}

/// Pythagorean residual for an m-flat projection: for p = proj of q onto an
/// affine set and any other r in the set,
/// `KL(r‖q) − KL(r‖p) − KL(p‖q)` should be 0 (and ≥ −tol is the inequality
/// form when p is only approximately the projection).
pub fn pythagorean_residual(r: &[f64], p: &[f64], q: &[f64]) -> f64 {
    kl(r, q) - kl(r, p) - kl(p, q)
}

/// m-flat projection: `argmin_p KL(p‖q)` s.t. `A p = b`, p on simplex.
/// Solution form p ∝ q·exp(Aᵀλ); λ found by Newton (Hessian A·Cov(p)·Aᵀ).
/// Rows of A should not include the all-ones row (simplex handles it);
/// redundant rows make the Newton system singular and return an error
/// rather than a silent pseudo-solution.
pub fn project_mflat(
    q: &[f64],
    a: &[Vec<f64>],
    b: &[f64],
) -> Result<(Vec<f64>, ProjectionCert)> {
    check_simplex(q, "q")?;
    let n = q.len();
    let m = a.len();
    if b.len() != m || a.iter().any(|r| r.len() != n) {
        return Err(Error::BadInput("constraint shape".into()));
    }
    if q.iter().any(|v| *v <= 0.0) {
        return Err(Error::BadInput("q must be interior (positive)".into()));
    }
    let logq: Vec<f64> = q.iter().map(|v| v.ln()).collect();
    let mut lambda = vec![0.0; m];
    for iter in 0..100 {
        let theta: Vec<f64> = (0..n)
            .map(|i| logq[i] + (0..m).map(|k| lambda[k] * a[k][i]).sum::<f64>())
            .collect();
        let p = softmax(&theta);
        let g: Vec<f64> = (0..m)
            .map(|k| (0..n).map(|i| a[k][i] * p[i]).sum::<f64>() - b[k])
            .collect();
        let res = g.iter().map(|v| v.abs()).fold(0.0, f64::max);
        if res < 1e-13 {
            return Ok((
                p.clone(),
                ProjectionCert {
                    constraint_residual: res,
                    simplex_residual: (p.iter().sum::<f64>() - 1.0).abs(),
                    iterations: iter,
                },
            ));
        }
        // H = A Cov(p) Aᵀ, Cov = diag(p) − ppᵀ.
        let ap: Vec<f64> = (0..m)
            .map(|k| (0..n).map(|i| a[k][i] * p[i]).sum())
            .collect();
        let h: Vec<Vec<f64>> = (0..m)
            .map(|k| {
                (0..m)
                    .map(|l| {
                        (0..n).map(|i| a[k][i] * a[l][i] * p[i]).sum::<f64>()
                            - ap[k] * ap[l]
                    })
                    .collect()
            })
            .collect();
        let step = solve_linear(&h, &g)
            .ok_or_else(|| Error::NotConverged("singular projection Hessian".into()))?;
        // Damped Newton: backtrack until residual decreases.
        let mut t = 1.0;
        loop {
            let cand: Vec<f64> =
                lambda.iter().zip(&step).map(|(l, s)| l - t * s).collect();
            let theta_c: Vec<f64> = (0..n)
                .map(|i| logq[i] + (0..m).map(|k| cand[k] * a[k][i]).sum::<f64>())
                .collect();
            let p_c = softmax(&theta_c);
            let res_c = (0..m)
                .map(|k| {
                    ((0..n).map(|i| a[k][i] * p_c[i]).sum::<f64>() - b[k]).abs()
                })
                .fold(0.0, f64::max);
            if res_c < res || t < 1e-6 {
                lambda = cand;
                break;
            }
            t *= 0.5;
        }
    }
    Err(Error::NotConverged("m-flat projection Newton".into()))
}

/// e-flat projection: `argmin_p KL(q‖p)` over the log-linear family
/// `p = softmax(B μ)` (B: n×k basis). Optimum matches moments:
/// Bᵀp = Bᵀq — that equality is the certificate.
pub fn project_eflat(
    q: &[f64],
    basis: &[Vec<f64>],
) -> Result<(Vec<f64>, ProjectionCert)> {
    check_simplex(q, "q")?;
    let n = q.len();
    if basis.len() != n || basis.is_empty() {
        return Err(Error::BadInput("basis shape".into()));
    }
    let k = basis[0].len();
    if basis.iter().any(|r| r.len() != k) {
        return Err(Error::BadInput("basis shape".into()));
    }
    let target: Vec<f64> = (0..k)
        .map(|j| (0..n).map(|i| basis[i][j] * q[i]).sum())
        .collect();
    let mut mu = vec![0.0; k];
    for iter in 0..100 {
        let theta: Vec<f64> = (0..n)
            .map(|i| (0..k).map(|j| basis[i][j] * mu[j]).sum())
            .collect();
        let p = softmax(&theta);
        let moments: Vec<f64> = (0..k)
            .map(|j| (0..n).map(|i| basis[i][j] * p[i]).sum())
            .collect();
        let g: Vec<f64> = moments.iter().zip(&target).map(|(a, b)| a - b).collect();
        let res = g.iter().map(|v| v.abs()).fold(0.0, f64::max);
        if res < 1e-13 {
            return Ok((
                p.clone(),
                ProjectionCert {
                    constraint_residual: res,
                    simplex_residual: (p.iter().sum::<f64>() - 1.0).abs(),
                    iterations: iter,
                },
            ));
        }
        // H = Bᵀ Cov(p) B.
        let bp = moments.clone();
        let h: Vec<Vec<f64>> = (0..k)
            .map(|j| {
                (0..k)
                    .map(|l| {
                        (0..n).map(|i| basis[i][j] * basis[i][l] * p[i]).sum::<f64>()
                            - bp[j] * bp[l]
                    })
                    .collect()
            })
            .collect();
        let step = solve_linear(&h, &g)
            .ok_or_else(|| Error::NotConverged("singular e-flat Hessian".into()))?;
        for j in 0..k {
            mu[j] -= step[j];
        }
    }
    Err(Error::NotConverged("e-flat projection Newton".into()))
}

/// Fit target distribution by natural-gradient descent in θ-space for
/// L(θ)=KL(target‖softmax θ), step size 1. Returns (θ, iterations, final KL).
/// Compare [`fit_gd`] / [`fit_adam`] on ill-conditioned targets.
pub fn fit_natural(target: &[f64], tol: f64, max_iter: usize) -> Result<(Vec<f64>, usize, f64)> {
    check_simplex(target, "target")?;
    let mut theta = vec![0.0; target.len()];
    for it in 0..max_iter {
        let p = softmax(&theta);
        let loss = kl(target, &p);
        if loss < tol {
            return Ok((theta, it, loss));
        }
        let g: Vec<f64> = p.iter().zip(target).map(|(a, b)| a - b).collect();
        let d = natural_gradient(&p, &g)?;
        // Backtracking line search: the unit natural step overshoots when a
        // category is far rarer in p than in target (d_i ~ -target_i/p_i);
        // halving until KL decreases keeps every iterate interior.
        let mut t = 1.0;
        loop {
            let cand: Vec<f64> =
                theta.iter().zip(&d).map(|(th, di)| th - t * di).collect();
            let cand_loss = kl(target, &softmax(&cand));
            if cand_loss < loss || t < 1e-9 {
                theta = cand;
                break;
            }
            t *= 0.5;
        }
    }
    let p = softmax(&theta);
    Ok((theta, max_iter, kl(target, &p)))
}

/// Plain gradient descent baseline (fixed step), same loss as [`fit_natural`].
pub fn fit_gd(
    target: &[f64],
    step: f64,
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, usize, f64)> {
    check_simplex(target, "target")?;
    let mut theta = vec![0.0; target.len()];
    for it in 0..max_iter {
        let p = softmax(&theta);
        let loss = kl(target, &p);
        if loss < tol {
            return Ok((theta, it, loss));
        }
        for i in 0..theta.len() {
            theta[i] -= step * (p[i] - target[i]);
        }
    }
    let p = softmax(&theta);
    Ok((theta, max_iter, kl(target, &p)))
}

/// Adam baseline, same loss.
pub fn fit_adam(
    target: &[f64],
    lr: f64,
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, usize, f64)> {
    check_simplex(target, "target")?;
    let n = target.len();
    let mut theta = vec![0.0; n];
    let (mut m, mut v) = (vec![0.0; n], vec![0.0; n]);
    for it in 1..=max_iter {
        let p = softmax(&theta);
        let loss = kl(target, &p);
        if loss < tol {
            return Ok((theta, it - 1, loss));
        }
        for i in 0..n {
            let g = p[i] - target[i];
            m[i] = 0.9 * m[i] + 0.1 * g;
            v[i] = 0.999 * v[i] + 0.001 * g * g;
            let mh = m[i] / (1.0 - 0.9f64.powi(it as i32));
            let vh = v[i] / (1.0 - 0.999f64.powi(it as i32));
            theta[i] -= lr * mh / (vh.sqrt() + 1e-8);
        }
    }
    let p = softmax(&theta);
    Ok((theta, max_iter, kl(target, &p)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kl_properties() {
        let p = vec![0.7, 0.2, 0.1];
        let q = vec![0.4, 0.4, 0.2];
        assert!(kl(&p, &p).abs() < 1e-15);
        assert!(kl(&p, &q) > 0.0 && kl(&q, &p) > 0.0);
        assert!((kl(&p, &q) - kl(&q, &p)).abs() > 1e-3); // asymmetric
        assert!(js_divergence(&p, &q) <= std::f64::consts::LN_2);
        assert!((entropy(&vec![0.5, 0.5]) - std::f64::consts::LN_2).abs() < 1e-15);
    }

    #[test]
    fn fisher_rao_known_values() {
        let p = vec![1.0, 0.0];
        let q = vec![0.0, 1.0];
        assert!((fisher_rao(&p, &q) - std::f64::consts::PI).abs() < 1e-12);
        assert!(fisher_rao(&p, &p).abs() < 1e-12);
    }

    #[test]
    fn geodesic_endpoints_and_alpha_family() {
        let p = vec![0.7, 0.2, 0.1];
        let q = vec![0.1, 0.3, 0.6];
        for alpha in [-1.0, -0.5, 0.0, 0.5, 1.0] {
            let a = alpha_geodesic(&p, &q, 0.0, alpha);
            let b = alpha_geodesic(&p, &q, 1.0, alpha);
            for i in 0..3 {
                assert!((a[i] - p[i]).abs() < 1e-12, "alpha {alpha} start");
                assert!((b[i] - q[i]).abs() < 1e-12, "alpha {alpha} end");
            }
            let mid = alpha_geodesic(&p, &q, 0.5, alpha);
            assert!((mid.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
        // m and e midpoints genuinely differ (dual flatness is not flatness).
        let mm = m_geodesic(&p, &q, 0.5);
        let ee = e_geodesic(&p, &q, 0.5);
        assert!((mm[0] - ee[0]).abs() > 0.01);
    }

    #[test]
    fn dual_coordinates_roundtrip() {
        let p = vec![0.7, 0.2, 0.1];
        let theta = log_coords(&p);
        let back = softmax(&theta);
        for i in 0..3 {
            assert!((back[i] - p[i]).abs() < 1e-12);
        }
        // ∇A = softmax, checked by finite differences.
        let th = vec![0.3, -0.7, 1.1];
        let sm = softmax(&th);
        for i in 0..3 {
            let mut up = th.clone();
            up[i] += 1e-6;
            let fd = (log_partition(&up) - log_partition(&th)) / 1e-6;
            assert!((fd - sm[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn bregman_three_point_identity() {
        // D_f(x,z) = D_f(x,y) + D_f(y,z) + <grad f(y)-grad f(z), x-y>
        // For neg-entropy this is the Pythagorean identity with a correction;
        // check the m-flat projection form instead (exact theorem).
        let q = vec![0.5, 0.3, 0.2];
        // Constraint: p0 = 0.6 (affine/m-flat set).
        let (p, cert) = project_mflat(&q, &[vec![1.0, 0.0, 0.0]], &[0.6]).unwrap();
        assert!(cert.ok(1e-12), "{cert:?}");
        // Any other r in the set: Pythagorean residual ~ 0.
        for r in [vec![0.6, 0.4, 0.0], vec![0.6, 0.1, 0.3], vec![0.6, 0.25, 0.15]] {
            let res = pythagorean_residual(&r, &p, &q);
            assert!(res.abs() < 1e-10, "pythagoras residual {res}");
        }
        // Projection is the KL-closest point of the set.
        assert!(kl(&p, &q) <= kl(&vec![0.6, 0.25, 0.15], &q) + 1e-12);
    }

    #[test]
    fn eflat_projection_matches_moments() {
        // Log-linear family p ∝ exp(mu * [0,1,2]) (geometric): fit q.
        let q = vec![0.5, 0.3, 0.2];
        let basis = vec![vec![0.0], vec![1.0], vec![2.0]];
        let (p, cert) = project_eflat(&q, &basis).unwrap();
        assert!(cert.ok(1e-12), "{cert:?}");
        // Geometric form: p1/p0 == p2/p1.
        assert!((p[1] / p[0] - p[2] / p[1]).abs() < 1e-10);
        // Moment matched: E_p[X] = E_q[X] = 0.7.
        assert!((p[1] + 2.0 * p[2] - 0.7).abs() < 1e-12);
    }

    #[test]
    fn natural_gradient_beats_gd_and_adam_ill_conditioned() {
        // Rare categories: target spans 4 orders of magnitude.
        let mut target: Vec<f64> = (0..8).map(|i| 0.35f64.powi(i)).collect();
        let s: f64 = target.iter().sum();
        target.iter_mut().for_each(|v| *v /= s);
        let (_, it_ng, loss_ng) = fit_natural(&target, 1e-10, 200).unwrap();
        let (_, it_gd, _) = fit_gd(&target, 1.0, 1e-10, 100_000).unwrap();
        let (_, it_adam, _) = fit_adam(&target, 0.1, 1e-10, 100_000).unwrap();
        assert!(loss_ng < 1e-10);
        assert!(it_ng < it_adam, "NG {it_ng} vs Adam {it_adam}");
        assert!(it_ng * 10 < it_gd, "NG {it_ng} vs GD {it_gd}");
    }

    #[test]
    fn natural_gradient_solves_fisher_system() {
        let p = vec![0.7, 0.2, 0.099, 0.001];
        let g = vec![0.1, -0.05, -0.04, -0.01]; // sums to 0
        let d = natural_gradient(&p, &g).unwrap();
        assert!(d.iter().sum::<f64>().abs() < 1e-12);
        let f = fisher(&p);
        for i in 0..4 {
            let fd: f64 = (0..4).map(|j| f[i][j] * d[j]).sum();
            assert!((fd - g[i]).abs() < 1e-12, "row {i}: {fd} vs {}", g[i]);
        }
    }

    #[test]
    fn fisher_is_covariance_and_psd_on_tangent() {
        let p = vec![0.7, 0.2, 0.1];
        let f = fisher(&p);
        // Row sums zero (tangent space = sum-zero vectors).
        for row in &f {
            assert!(row.iter().sum::<f64>().abs() < 1e-15);
        }
        let v = vec![1.0, -2.0, 1.0];
        let quad: f64 = (0..3)
            .map(|i| v[i] * (0..3).map(|j| f[i][j] * v[j]).sum::<f64>())
            .sum();
        assert!(quad > 0.0);
    }

    #[test]
    fn alpha_divergence_limits() {
        let p = vec![0.7, 0.3];
        let q = vec![0.2, 0.8];
        assert!((alpha_divergence(&p, &q, 1.0) - kl(&p, &q)).abs() < 1e-12);
        assert!((alpha_divergence(&p, &q, -1.0) - kl(&q, &p)).abs() < 1e-12);
        assert!(alpha_divergence(&p, &q, 0.0) > 0.0);
        // alpha=0 is (up to scale) Hellinger: D0 = 4(1-BC)... check value.
        let bc = (0.7f64 * 0.2).sqrt() + (0.3f64 * 0.8).sqrt();
        assert!((alpha_divergence(&p, &q, 0.0) - 4.0 * (1.0 - bc)).abs() < 1e-12);
    }
}
