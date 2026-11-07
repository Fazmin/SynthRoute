//! Small dense matrix helpers for copulas. Matrices are square and stored row by
//! row. Results are identical across thread counts.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// A square matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Square {
    n: usize,
    data: Vec<f64>,
}

impl Square {
    pub fn zeros(n: usize) -> Self {
        Self {
            n,
            data: vec![0.0; n * n],
        }
    }

    pub fn identity(n: usize) -> Self {
        let mut matrix = Self::zeros(n);
        for i in 0..n {
            matrix.set(i, i, 1.0);
        }
        matrix
    }

    pub fn from_rows(rows: &[Vec<f64>]) -> Self {
        let n = rows.len();
        let data = rows.iter().flat_map(|row| row.iter().copied()).collect();
        Self { n, data }
    }

    pub fn size(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn get(&self, row: usize, column: usize) -> f64 {
        self.data[row * self.n + column]
    }

    #[inline]
    pub fn set(&mut self, row: usize, column: usize, value: f64) {
        self.data[row * self.n + column] = value;
    }

    /// The submatrix at the given rows and columns.
    pub fn select(&self, indices: &[usize]) -> Square {
        let mut result = Square::zeros(indices.len());
        for (i, &row) in indices.iter().enumerate() {
            for (j, &column) in indices.iter().enumerate() {
                result.set(i, j, self.get(row, column));
            }
        }
        result
    }

    /// The lower Cholesky factor, or `None` if the matrix isn't positive definite.
    pub fn cholesky(&self) -> Option<Square> {
        let n = self.n;
        let mut lower = Square::zeros(n);
        for i in 0..n {
            for j in 0..=i {
                let mut sum = self.get(i, j);
                for k in 0..j {
                    sum -= lower.get(i, k) * lower.get(j, k);
                }
                if i == j {
                    if sum.is_nan() || sum <= 0.0 {
                        return None;
                    }
                    lower.set(i, i, sum.sqrt());
                } else {
                    lower.set(i, j, sum / lower.get(j, j));
                }
            }
        }
        Some(lower)
    }

    /// Multiplies a lower triangular matrix by a vector, writing into `out`.
    pub fn lower_mul(&self, vector: &[f64], out: &mut [f64]) {
        for (i, slot) in out.iter_mut().enumerate().take(self.n) {
            let mut sum = 0.0;
            for (j, value) in vector.iter().enumerate().take(i + 1) {
                sum += self.get(i, j) * value;
            }
            *slot = sum;
        }
    }

    /// Solves `L x = b` for this lower triangular matrix.
    pub fn solve_lower(&self, b: &[f64]) -> Vec<f64> {
        let mut x = b.to_vec();
        for i in 0..self.n {
            let known: f64 = (0..i).map(|j| self.get(i, j) * x[j]).sum();
            x[i] = (x[i] - known) / self.get(i, i);
        }
        x
    }

    /// Solves `Lᵀ x = b` for this lower triangular matrix.
    pub fn solve_lower_transpose(&self, b: &[f64]) -> Vec<f64> {
        let mut x = b.to_vec();
        for i in (0..self.n).rev() {
            let known: f64 = ((i + 1)..self.n).map(|j| self.get(j, i) * x[j]).sum();
            x[i] = (x[i] - known) / self.get(i, i);
        }
        x
    }
}

/// Pearson correlation of columns of equal length, with 1 on the diagonal. A
/// constant column correlates 0 with everything.
pub fn correlation_matrix(columns: &[Vec<f64>]) -> Square {
    let d = columns.len();
    let rows = columns.first().map_or(0, Vec::len);
    if d == 0 || rows == 0 {
        return Square::identity(d);
    }
    let centered: Vec<(Vec<f64>, f64)> = columns
        .par_iter()
        .map(|column| {
            let mean = column.iter().sum::<f64>() / rows as f64;
            let values: Vec<f64> = column.iter().map(|v| v - mean).collect();
            let norm = values.iter().map(|v| v * v).sum::<f64>().sqrt();
            (values, norm)
        })
        .collect();
    let pairs: Vec<(usize, usize)> = (0..d)
        .flat_map(|i| ((i + 1)..d).map(move |j| (i, j)))
        .collect();
    let values: Vec<f64> = pairs
        .par_iter()
        .map(|&(i, j)| {
            let (a, norm_a) = &centered[i];
            let (b, norm_b) = &centered[j];
            if *norm_a <= 0.0 || *norm_b <= 0.0 {
                return 0.0;
            }
            let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            (dot / (norm_a * norm_b)).clamp(-1.0, 1.0)
        })
        .collect();
    let mut matrix = Square::identity(d);
    for (&(i, j), value) in pairs.iter().zip(values) {
        matrix.set(i, j, value);
        matrix.set(j, i, value);
    }
    matrix
}

/// Smallest eigenvalue kept when repairing a matrix (decision D-012).
const EIGENVALUE_FLOOR: f64 = 1e-6;

/// Makes a symmetric matrix a valid correlation matrix: positive definite with
/// unit diagonal. Eigenvalues below a small floor are raised to it. A matrix that
/// already qualifies with room to spare is returned unchanged.
pub fn repair_correlation(matrix: &Square) -> Square {
    let n = matrix.size();
    if n == 0 {
        return matrix.clone();
    }
    let mut floored = matrix.clone();
    for i in 0..n {
        floored.set(i, i, floored.get(i, i) - EIGENVALUE_FLOOR);
    }
    if floored.cholesky().is_some() {
        return matrix.clone();
    }
    let source = faer::Mat::from_fn(n, n, |i, j| 0.5 * (matrix.get(i, j) + matrix.get(j, i)));
    let Ok(decomposition) = source.self_adjoint_eigen(faer::Side::Lower) else {
        return Square::identity(n);
    };
    let vectors = decomposition.U();
    let values = decomposition.S().column_vector();
    let mut rebuilt = Square::zeros(n);
    for i in 0..n {
        for j in 0..=i {
            let sum: f64 = (0..n)
                .map(|k| {
                    let eigenvalue = values[k];
                    let eigenvalue = if eigenvalue.is_finite() {
                        eigenvalue.max(EIGENVALUE_FLOOR)
                    } else {
                        EIGENVALUE_FLOOR
                    };
                    vectors[(i, k)] * eigenvalue * vectors[(j, k)]
                })
                .sum();
            rebuilt.set(i, j, sum);
            rebuilt.set(j, i, sum);
        }
    }
    // Rescales back to a unit diagonal, which keeps it positive definite.
    let scales: Vec<f64> = (0..n)
        .map(|i| rebuilt.get(i, i).max(f64::MIN_POSITIVE).sqrt())
        .collect();
    let mut result = Square::identity(n);
    for i in 0..n {
        for j in 0..i {
            let value = (rebuilt.get(i, j) / (scales[i] * scales[j])).clamp(-1.0, 1.0);
            result.set(i, j, value);
            result.set(j, i, value);
        }
    }
    if result.cholesky().is_some() {
        result
    } else {
        Square::identity(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use synthroute_core::SynthRng;

    fn close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} != {expected} (tolerance {tolerance})"
        );
    }

    #[test]
    fn cholesky_matches_a_hand_worked_example() {
        // [[4, 2], [2, 3]] has factor [[2, 0], [1, √2]].
        let matrix = Square::from_rows(&[vec![4.0, 2.0], vec![2.0, 3.0]]);
        let lower = matrix.cholesky().unwrap();
        close(lower.get(0, 0), 2.0, 1e-12);
        close(lower.get(1, 0), 1.0, 1e-12);
        close(lower.get(1, 1), 2f64.sqrt(), 1e-12);
        assert_eq!(lower.get(0, 1), 0.0);
    }

    #[test]
    fn cholesky_rejects_non_positive_definite_and_nan() {
        assert!(
            Square::from_rows(&[vec![1.0, 2.0], vec![2.0, 1.0]])
                .cholesky()
                .is_none()
        );
        assert!(Square::from_rows(&[vec![f64::NAN]]).cholesky().is_none());
        assert!(
            Square::from_rows(&[vec![1.0, 1.0], vec![1.0, 1.0]])
                .cholesky()
                .is_none()
        );
    }

    #[test]
    fn triangular_solves_invert_multiplication() {
        let lower = Square::from_rows(&[vec![4.0, 2.0], vec![2.0, 3.0]])
            .cholesky()
            .unwrap();
        let x = lower.solve_lower(&[2.0, 5.0]);
        let mut back = [0.0; 2];
        lower.lower_mul(&x, &mut back);
        close(back[0], 2.0, 1e-12);
        close(back[1], 5.0, 1e-12);
        // Solving through both factors solves the original system: [[4,2],[2,3]] x = b.
        let solved = lower.solve_lower_transpose(&lower.solve_lower(&[8.0, 7.0]));
        close(solved[0], 1.25, 1e-12);
        close(solved[1], 1.5, 1e-12);
    }

    #[test]
    fn correlation_matches_hand_worked_values() {
        let x = vec![1.0, 2.0, 3.0];
        let up = vec![2.0, 4.0, 6.0];
        let down = vec![3.0, 2.0, 1.0];
        let flat = vec![5.0, 5.0, 5.0];
        let matrix = correlation_matrix(&[x, up, down, flat]);
        close(matrix.get(0, 1), 1.0, 1e-12);
        close(matrix.get(0, 2), -1.0, 1e-12);
        close(matrix.get(0, 3), 0.0, 1e-12);
        close(matrix.get(3, 3), 1.0, 1e-12);
        close(matrix.get(1, 0), matrix.get(0, 1), 0.0);
    }

    #[test]
    fn correlation_does_not_depend_on_thread_count() {
        let mut rng = SynthRng::new(1);
        let columns: Vec<Vec<f64>> = (0..6)
            .map(|_| (0..500).map(|_| rng.normal()).collect())
            .collect();
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| correlation_matrix(&columns))
        };
        assert_eq!(run(1), run(4));
    }

    #[test]
    fn valid_matrices_pass_through_repair_unchanged() {
        let matrix = Square::from_rows(&[vec![1.0, 0.5], vec![0.5, 1.0]]);
        assert_eq!(repair_correlation(&matrix), matrix);
    }

    #[test]
    fn perfectly_correlated_columns_get_repaired_and_stay_close() {
        let matrix = Square::from_rows(&[vec![1.0, 1.0], vec![1.0, 1.0]]);
        let repaired = repair_correlation(&matrix);
        assert!(repaired.cholesky().is_some());
        close(repaired.get(0, 0), 1.0, 1e-12);
        close(repaired.get(0, 1), 1.0, 1e-4);
    }

    #[test]
    fn an_impossible_correlation_matrix_gets_repaired() {
        // A close to B, B close to C, A opposite C: no real data can do this.
        let matrix = Square::from_rows(&[
            vec![1.0, 0.9, -0.9],
            vec![0.9, 1.0, 0.9],
            vec![-0.9, 0.9, 1.0],
        ]);
        assert!(matrix.cholesky().is_none());
        let repaired = repair_correlation(&matrix);
        assert!(repaired.cholesky().is_some());
        for i in 0..3 {
            close(repaired.get(i, i), 1.0, 1e-12);
        }
    }

    #[test]
    fn nan_matrices_fall_back_to_identity_rather_than_failing() {
        let matrix = Square::from_rows(&[vec![1.0, f64::NAN], vec![f64::NAN, 1.0]]);
        let repaired = repair_correlation(&matrix);
        assert!(repaired.cholesky().is_some());
    }

    #[test]
    fn select_takes_rows_and_columns() {
        let matrix = Square::from_rows(&[
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
            vec![7.0, 8.0, 9.0],
        ]);
        let picked = matrix.select(&[2, 0]);
        assert_eq!(picked, Square::from_rows(&[vec![9.0, 7.0], vec![3.0, 1.0]]));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(30))]

        // Any symmetric matrix with entries in [-1, 1] must become usable.
        #[test]
        fn repair_always_gives_a_factorable_unit_diagonal_matrix(
            entries in prop::collection::vec(-1f64..1.0, 36),
        ) {
            let n = 6;
            let mut matrix = Square::identity(n);
            for i in 0..n {
                for j in 0..i {
                    matrix.set(i, j, entries[i * n + j]);
                    matrix.set(j, i, entries[i * n + j]);
                }
            }
            let repaired = repair_correlation(&matrix);
            prop_assert!(repaired.cholesky().is_some());
            for i in 0..n {
                prop_assert!((repaired.get(i, i) - 1.0).abs() < 1e-9);
            }
        }
    }
}
