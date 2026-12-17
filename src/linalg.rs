// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Dense linear algebra on fixed-size arrays.
//!
//! Gaussian elimination with partial pivoting (the pivot is the entry of
//! largest magnitude in the column, the first one on ties), the algorithm
//! class of LAPACK `getrf`/`getrs` behind `numpy.linalg.solve` and `inv` used
//! by py78drums. Sizes are compile-time constants: no allocation.
//! [`solve_small`] solves 2×2 and 3×3 systems by Cramer's rule, without
//! branches, for the Newton step of the nonlinear roots. Meant for the small
//! systems of the nonlinear roots (up to about 8×8).

// Matrix code indexes rows and columns as in the formulas.
#![allow(clippy::needless_range_loop)]

/// The matrix is singular: no nonzero pivot in a column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Singular {
    /// Column (elimination step) without a nonzero pivot.
    pub column: usize,
}

impl std::fmt::Display for Singular {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "singular matrix: no pivot in column {}", self.column)
    }
}

impl std::error::Error for Singular {}

/// LU factorisation with partial pivoting, in place: `P·A = L·U`.
///
/// On return `a` holds `U` on and above the diagonal and the multipliers of
/// `L` (unit diagonal) below it; `perm[k]` is the original row now at row
/// `k`.
pub fn lu_in_place<const N: usize>(
    a: &mut [[f64; N]; N],
    perm: &mut [usize; N],
) -> Result<(), Singular> {
    for (k, p) in perm.iter_mut().enumerate() {
        *p = k;
    }
    for k in 0..N {
        let mut piv = k;
        let mut best = a[k][k].abs();
        for (r, row) in a.iter().enumerate().skip(k + 1) {
            if row[k].abs() > best {
                best = row[k].abs();
                piv = r;
            }
        }
        if best == 0.0 || !best.is_finite() {
            return Err(Singular { column: k });
        }
        if piv != k {
            a.swap(piv, k);
            perm.swap(piv, k);
        }
        let pivot = a[k][k];
        for r in (k + 1)..N {
            let m = a[r][k] / pivot;
            a[r][k] = m;
            if m != 0.0 {
                for c in (k + 1)..N {
                    a[r][c] -= m * a[k][c];
                }
            }
        }
    }
    Ok(())
}

/// Solve `A·x = b` given the factorisation of [`lu_in_place`]; returns `x`.
pub fn lu_solve<const N: usize>(lu: &[[f64; N]; N], perm: &[usize; N], b: &[f64; N]) -> [f64; N] {
    let mut x = [0.0; N];
    for k in 0..N {
        x[k] = b[perm[k]];
    }
    // Forward substitution with the unit lower triangle.
    for r in 1..N {
        let mut s = x[r];
        for c in 0..r {
            s -= lu[r][c] * x[c];
        }
        x[r] = s;
    }
    // Back substitution with the upper triangle.
    for r in (0..N).rev() {
        let mut s = x[r];
        for c in (r + 1)..N {
            s -= lu[r][c] * x[c];
        }
        x[r] = s / lu[r][r];
    }
    x
}

/// Solve `A·x = b`; `a` is overwritten by its factorisation.
pub fn solve<const N: usize>(a: &mut [[f64; N]; N], b: &[f64; N]) -> Result<[f64; N], Singular> {
    let mut perm = [0; N];
    lu_in_place(a, &mut perm)?;
    Ok(lu_solve(a, &perm, b))
}

/// Solve `a·x = b` for a small system (`a` is overwritten for N > 3): Cramer's
/// rule (adjugate over the determinant) for N = 2 and 3, Gaussian elimination
/// with partial pivoting ([`solve`]) otherwise. No pivoting: meant for the
/// Newton step of the nonlinear roots, whose Jacobian `I + Z·G` is well
/// conditioned; a zero or non-finite determinant is reported as [`Singular`].
pub fn solve_small<const N: usize>(
    a: &mut [[f64; N]; N],
    b: &[f64; N],
) -> Result<[f64; N], Singular> {
    let mut x = [0.0; N];
    if N == 2 {
        let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
        if det == 0.0 || !det.is_finite() {
            return Err(Singular { column: 0 });
        }
        let inv = 1.0 / det;
        x[0] = (a[1][1] * b[0] - a[0][1] * b[1]) * inv;
        x[1] = (a[0][0] * b[1] - a[1][0] * b[0]) * inv;
        return Ok(x);
    }
    if N == 3 {
        let m = |r: usize, c: usize| a[r][c];
        let c00 = m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1);
        let c01 = m(1, 2) * m(2, 0) - m(1, 0) * m(2, 2);
        let c02 = m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0);
        let det = m(0, 0) * c00 + m(0, 1) * c01 + m(0, 2) * c02;
        if det == 0.0 || !det.is_finite() {
            return Err(Singular { column: 0 });
        }
        let inv = 1.0 / det;
        let c10 = m(0, 2) * m(2, 1) - m(0, 1) * m(2, 2);
        let c11 = m(0, 0) * m(2, 2) - m(0, 2) * m(2, 0);
        let c12 = m(0, 1) * m(2, 0) - m(0, 0) * m(2, 1);
        let c20 = m(0, 1) * m(1, 2) - m(0, 2) * m(1, 1);
        let c21 = m(0, 2) * m(1, 0) - m(0, 0) * m(1, 2);
        let c22 = m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0);
        x[0] = (c00 * b[0] + c10 * b[1] + c20 * b[2]) * inv;
        x[1] = (c01 * b[0] + c11 * b[1] + c21 * b[2]) * inv;
        x[2] = (c02 * b[0] + c12 * b[1] + c22 * b[2]) * inv;
        return Ok(x);
    }
    solve(a, b)
}

/// Inverse of `A`, column by column from one factorisation.
pub fn invert<const N: usize>(a: &[[f64; N]; N]) -> Result<[[f64; N]; N], Singular> {
    let mut lu = *a;
    let mut perm = [0; N];
    lu_in_place(&mut lu, &mut perm)?;
    let mut inv = [[0.0; N]; N];
    for c in 0..N {
        let mut e = [0.0; N];
        e[c] = 1.0;
        let col = lu_solve(&lu, &perm, &e);
        for (r, row) in inv.iter_mut().enumerate() {
            row[c] = col[r];
        }
    }
    Ok(inv)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mat_vec<const N: usize>(a: &[[f64; N]; N], x: &[f64; N]) -> [f64; N] {
        let mut y = [0.0; N];
        for (r, row) in a.iter().enumerate() {
            y[r] = row.iter().zip(x).map(|(p, q)| p * q).sum();
        }
        y
    }

    #[test]
    fn solves_a_system_that_needs_pivoting() {
        // Zero in the first pivot position: fails without row exchanges.
        let a = [[0.0, 2.0, 1.0], [1.0, 1.0, 0.0], [3.0, 0.0, 1.0]];
        let x_true = [1.0, -2.0, 0.5];
        let b = mat_vec(&a, &x_true);
        let x = solve(&mut a.clone(), &b).unwrap();
        for (p, q) in x.iter().zip(&x_true) {
            assert!((p - q).abs() < 1e-15, "{x:?}");
        }
    }

    #[test]
    fn inverse_times_matrix_is_identity() {
        let a = [
            [4.0, -1.0, 0.0, 0.2],
            [-1.0, 4.0, -1.0, 0.0],
            [0.0, -1.0, 4.0, -1.0],
            [0.3, 0.0, -1.0, 3.0],
        ];
        let inv = invert(&a).unwrap();
        for r in 0..4 {
            for c in 0..4 {
                let s: f64 = (0..4).map(|k| a[r][k] * inv[k][c]).sum();
                let e = if r == c { 1.0 } else { 0.0 };
                assert!((s - e).abs() < 1e-15, "({r},{c}): {s}");
            }
        }
    }

    #[test]
    fn reports_a_singular_matrix() {
        let a = [[1.0, 2.0], [2.0, 4.0]];
        assert_eq!(invert(&a), Err(Singular { column: 1 }));
    }

    /// Cramer's rule against the elimination with pivoting on many 2×2 and
    /// 3×3 systems of the Newton kind (I + a dense matrix) and on general
    /// ones; N = 4 goes through the elimination unchanged.
    #[test]
    fn solve_small_agrees_with_elimination() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        fn check<const N: usize>(a: [[f64; N]; N], b: [f64; N]) {
            let x = solve_small(&mut a.clone(), &b).unwrap();
            let y = solve(&mut a.clone(), &b).unwrap();
            let scale = y.iter().fold(1e-300f64, |m, v| m.max(v.abs()));
            for (p, q) in x.iter().zip(&y) {
                assert!((p - q).abs() <= 1e-12 * scale, "{a:?} {b:?}: {x:?} {y:?}");
            }
        }
        for k in 0..2000 {
            let newton = k % 2 == 0;
            let mut a2 = [[0.0; 2]; 2];
            let mut a3 = [[0.0; 3]; 3];
            let mut a4 = [[0.0; 4]; 4];
            for r in 0..4 {
                for c in 0..4 {
                    let v = rnd() * if newton { 50.0 } else { 1.0 };
                    let d = if newton && r == c { 1.0 } else { 0.0 };
                    if r < 2 && c < 2 {
                        a2[r][c] = d + v;
                    }
                    if r < 3 && c < 3 {
                        a3[r][c] = d + v;
                    }
                    a4[r][c] = d + v;
                }
            }
            let b = [rnd(), rnd(), rnd(), rnd()];
            check(a2, [b[0], b[1]]);
            check(a3, [b[0], b[1], b[2]]);
            check(a4, b);
        }
    }

    #[test]
    fn solve_small_reports_a_singular_matrix() {
        let a2 = [[1.0, 2.0], [2.0, 4.0]];
        assert!(solve_small(&mut a2.clone(), &[1.0, 1.0]).is_err());
        let a3 = [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 1.0, 1.0]];
        assert!(solve_small(&mut a3.clone(), &[1.0, 1.0, 1.0]).is_err());
        let a3 = [[1.0, 0.0, 0.0], [0.0, f64::NAN, 0.0], [0.0, 0.0, 1.0]];
        assert!(solve_small(&mut a3.clone(), &[1.0, 1.0, 1.0]).is_err());
    }
}
