//! Proving ground: natural gradient vs GD/Adam on an ill-conditioned
//! (rare-category) target; projection certificate residuals; checksum for
//! Thor/ProArt comparison.
use info_geometry_cert::*;

fn fnv(s: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn main() {
    let mut lines = String::new();
    let mut target: Vec<f64> = (0..8).map(|i| 0.35f64.powi(i)).collect();
    let s: f64 = target.iter().sum();
    target.iter_mut().for_each(|v| *v /= s);
    let (_, it_ng, loss_ng) = fit_natural(&target, 1e-10, 200).unwrap();
    let (_, it_gd, _) = fit_gd(&target, 1.0, 1e-10, 100_000).unwrap();
    let (_, it_adam, _) = fit_adam(&target, 0.1, 1e-10, 100_000).unwrap();
    lines += &format!(
        "fit KL<1e-10: natural {it_ng} iters (loss {loss_ng:.3e}), adam {it_adam}, gd {it_gd}\n"
    );
    let q = vec![0.5, 0.3, 0.2];
    let (p, cert) = project_mflat(&q, &[vec![1.0, 0.0, 0.0]], &[0.6]).unwrap();
    let res = pythagorean_residual(&vec![0.6, 0.1, 0.3], &p, &q);
    lines += &format!(
        "mflat proj {p:?} cert_res {:.3e} pythagoras {:.3e}\n",
        cert.constraint_residual, res
    );
    let (pe, certe) = project_eflat(&q, &[vec![0.0], vec![1.0], vec![2.0]]).unwrap();
    lines += &format!(
        "eflat proj {pe:?} moment_res {:.3e}\n",
        certe.constraint_residual
    );
    print!("{lines}");
    println!("checksum {:016x}", fnv(&lines));
}
