"""Lecture 1, P16 (Homework): The LU decomposition and rank-one updates.

lu(A)              -- A = L U without row swaps (Theorem 6.106, Schur complements)
solve_lu(L, U, b)  -- forward + back substitution
sherman_morrison   -- update (A + u v^T)^{-1} from A^{-1} (Theorem 6.108)
"""
import time
import numpy as np

rng = np.random.default_rng(0)  # random number generator for test matrices


def lu(A):
    """Return L, U with A = L @ U (no row swaps).

    Step k: the multipliers c_i / a (a = pivot) go into column k of L, and the
    lower-right block is replaced by its Schur complement S = A' - (1/a) c r^T.
    """
    U = np.array(A, dtype=float)
    n = U.shape[0]
    L = np.eye(n)
    for k in range(n - 1):
        a = U[k, k]
        if a == 0:
            raise ZeroDivisionError("zero pivot: LU without row swaps does not exist")
        L[k+1:, k] = U[k+1:, k] / a                              # multipliers
        U[k+1:, k:] -= np.outer(L[k+1:, k], U[k, k:])            # Schur complement
        # (np.outer(l, r) is the rank-one matrix l r^T; the column k becomes 0)
    return L, U


def forward_sub(L, b):
    """Solve L y = b from the top (L lower triangular)."""
    n = len(b)
    y = np.zeros(n)
    for i in range(n):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    return y


def back_sub(U, y):
    """Solve U x = y from the bottom (U upper triangular)."""
    n = len(y)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i+1:] @ x[i+1:]) / U[i, i]
    return x


def solve_lu(L, U, b):
    """Solve L U x = b by forward and back substitution."""
    return back_sub(U, forward_sub(L, np.asarray(b, dtype=float)))


def inverse_lu(A):
    """A^{-1} column by column: the j-th column solves A x = e_j (one LU, n solves)."""
    L, U = lu(A)
    n = A.shape[0]
    return np.column_stack([solve_lu(L, U, e) for e in np.eye(n)])


def sherman_morrison(Ainv, u, v):
    """(A + u v^T)^{-1} = A^{-1} - (A^{-1} u)(v^T A^{-1}) / (1 + v^T A^{-1} u)."""
    Au = Ainv @ u
    vA = v @ Ainv
    return Ainv - np.outer(Au, vA) / (1.0 + v @ Au)


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=False)

    # --- 1. LU decomposition ------------------------------------------------
    A = np.array([[2, 1, 1], [4, 3, 3], [8, 7, 9]], dtype=float)  # Example 6.107
    L, U = lu(A)
    print("Example 6.107:\nL =\n", L, "\nU =\n", U)
    assert np.allclose(L, [[1, 0, 0], [2, 1, 0], [4, 3, 1]])
    assert np.allclose(U, [[2, 1, 1], [0, 1, 1], [0, 0, 2]])
    x = solve_lu(L, U, [5, 13, 31])
    print("solution of A x = (5, 13, 31):", x)
    assert np.allclose(x, [1, 2, 1])

    for _ in range(100):
        A = rng.normal(size=(6, 6))
        L, U = lu(A)
        assert np.allclose(L @ U, A)
        assert np.allclose(np.tril(L), L) and np.allclose(np.diag(L), 1)  # unit lower
        assert np.allclose(np.triu(U), U)                                 # upper
    print("L @ U == A for 100 random 6x6 matrices  OK")

    # --- 2. solve_lu vs np.linalg.solve --------------------------------------
    for _ in range(100):
        A, b = rng.normal(size=(8, 8)), rng.normal(size=8)
        L, U = lu(A)
        assert np.allclose(solve_lu(L, U, b), np.linalg.solve(A, b))
    print("solve_lu == np.linalg.solve on 100 random 8x8 systems  OK")

    # --- 3. Tiny pivot: why we need partial pivoting -------------------------
    A = np.array([[1e-17, 1], [1, 1]])
    b = np.array([1.0, 2.0])
    L, U = lu(A)
    print("\nA = [[1e-17, 1], [1, 1]],  b = (1, 2)")
    print("  L =", L.tolist(), " U =", U.tolist())
    print("  without row swap:", solve_lu(L, U, b))
    P = np.array([[0, 1], [1, 0]])          # swap the two rows
    L2, U2 = lu(P @ A)
    print("  with row swap:   ", solve_lu(L2, U2, P @ b))
    print("  np.linalg.solve: ", np.linalg.solve(A, b))

    # --- 4. Sherman-Morrison: adding data rows one at a time -----------------
    X = rng.normal(size=(200, 50))
    G_inv = inverse_lu(X.T @ X)                      # (X^T X)^{-1}, our own code
    assert np.allclose(G_inv, np.linalg.inv(X.T @ X))
    new_rows = rng.normal(size=(100, 50))

    t0 = time.perf_counter()
    for r in new_rows:
        # adding the row r to X changes X^T X by r r^T  (a rank-one update)
        G_inv = sherman_morrison(G_inv, r, r)
    t_sm = time.perf_counter() - t0

    X_full = np.vstack([X, new_rows])
    t0 = time.perf_counter()
    G_scratch = inverse_lu(X_full.T @ X_full)
    t_scratch_once = time.perf_counter() - t0

    # recomputing from scratch after EVERY new row (the fair comparison)
    t0 = time.perf_counter()
    Xc = X.copy()
    for r in new_rows:
        Xc = np.vstack([Xc, r])
        inverse_lu(Xc.T @ Xc)
    t_scratch_each = time.perf_counter() - t0

    err = np.abs(G_inv - G_scratch).max() / np.abs(G_scratch).max()
    print(f"\nSherman-Morrison after 100 updates vs from scratch: relative error {err:.1e}")
    assert np.allclose(G_inv, G_scratch)
    print(f"  100 Sherman-Morrison updates:          {t_sm*1e3:8.2f} ms")
    print(f"  1 inverse from scratch (final matrix): {t_scratch_once*1e3:8.2f} ms")
    print(f"  100 inverses from scratch (each step): {t_scratch_each*1e3:8.2f} ms")
