"""Lecture 1, P15 (Homework): Tensors with NumPy.

Reshaping and unfoldings, np.einsum (Table 1), batched operations,
the Kronecker product (Remark 11.17) and rank-one tensors (Example 11.20).
"""
import time
import numpy as np

rng = np.random.default_rng(0)  # random number generator for test data


def rank_one(u, v, w):
    """Outer product u (x) v (x) w: T[i, j, k] = u[i] * v[j] * w[k]."""
    return np.einsum("i,j,k->ijk", u, v, w)


def my_rank(M, tol=1e-10):
    """Rank via a simple RREF (number of pivots), to stay independent of np.linalg."""
    R = np.array(M, dtype=float)
    m, n = R.shape
    r = 0
    for c in range(n):
        if r == m:
            break
        p = r + np.argmax(np.abs(R[r:, c]))
        if abs(R[p, c]) < tol:
            continue
        R[[r, p]] = R[[p, r]]
        R[r] /= R[r, c]
        for i in range(m):
            if i != r:
                R[i] -= R[i, c] * R[r]
        r += 1
    return r


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)

    # ------------------------------------------------------------------ 1
    print("=== 1. Reshaping and unfoldings ===")
    T = np.arange(24).reshape(2, 3, 4)
    flat = T.reshape(-1)
    # Row-major order: the LAST index changes fastest -> offset 12*i + 4*j + k
    for i in range(2):
        for j in range(3):
            for k in range(4):
                assert T[i, j, k] == flat[12 * i + 4 * j + k]
    print("T[i,j,k] == T.reshape(-1)[12i + 4j + k] for all indices  OK")

    U1 = T.reshape(2, 12)                       # mode-1 unfolding: rows indexed by i
    U2 = T.transpose(1, 0, 2).reshape(3, 8)     # mode-2 unfolding: rows indexed by j
    print("T.reshape(2, 12) =\n", U1)
    print("T.transpose(1, 0, 2).reshape(3, 8) =\n", U2)
    print(f"rank(2x12 unfolding) = {my_rank(U1)}, rank(3x8 unfolding) = {my_rank(U2)}",
          f"(np.linalg: {np.linalg.matrix_rank(U1)}, {np.linalg.matrix_rank(U2)})")

    # ------------------------------------------------------------------ 2
    print("\n=== 2. Table 1 with np.einsum ===")
    A, B = rng.normal(size=(3, 4)), rng.normal(size=(4, 5))
    S = rng.normal(size=(4, 4))
    x, y = rng.normal(size=4), rng.normal(size=4)
    checks = {
        "matrix product AB":   (np.einsum("ij,jk->ik", A, B),     A @ B),
        "trace tr(S)":         (np.einsum("ii->", S),             np.trace(S)),
        "dot product x^T y":   (np.einsum("i,i->", x, y),         x @ y),
        "outer product x (x) y": (np.einsum("i,j->ij", x, y),     np.outer(x, y)),
        "transpose A^T":       (np.einsum("ij->ji", A),           A.T),
        "bilinear x^T S y":    (np.einsum("i,ij,j->", x, S, y),   x @ S @ y),
    }
    for name, (ein, ref) in checks.items():
        assert np.allclose(ein, ref)
        print(f"  {name:24s} OK")

    # batch of 100 random 4x4 matrices
    Ab = rng.normal(size=(100, 4, 4))
    Bb = rng.normal(size=(100, 4, 4))

    t0 = time.perf_counter()
    traces_e = np.einsum("bii->b", Ab)                 # all 100 traces at once
    prods_e = np.einsum("bij,bjk->bik", Ab, Bb)        # all 100 products at once
    t_einsum = time.perf_counter() - t0

    t0 = time.perf_counter()
    traces_l = np.array([np.trace(Ab[b]) for b in range(100)])
    prods_l = np.array([Ab[b] @ Bb[b] for b in range(100)])
    t_loop = time.perf_counter() - t0

    assert np.allclose(traces_e, traces_l) and np.allclose(prods_e, prods_l)
    print(f"  batch traces & products: einsum {t_einsum*1e6:.0f} us,"
          f" Python loop {t_loop*1e6:.0f} us  -> same results OK")

    # ------------------------------------------------------------------ 3
    print("\n=== 3. Kronecker product (Remark 11.17) ===")
    A = rng.normal(size=(3, 4))
    B = rng.normal(size=(2, 5))
    X = rng.normal(size=(4, 5))
    lhs = (A @ X @ B.T).reshape(-1)
    rhs = np.kron(A, B) @ X.reshape(-1)
    assert np.allclose(lhs, rhs)
    print("(A @ X @ B.T).reshape(-1) == np.kron(A, B) @ X.reshape(-1)  OK")
    n = 100
    print(f"For A, B in R^(100x100): np.kron(A, B) has {n**2} x {n**2} = {n**4:,} entries"
          f" (~{n**4 * 8 / 1e9:.1f} GB as float64)")
    print(f"  kron @ vec(X): ~{n**4:,} multiplications;"
          f"  A @ X @ B.T: ~{2 * n**3:,} multiplications")

    # ------------------------------------------------------------------ 4
    print("\n=== 4. Rank-one tensors (Example 11.20) ===")
    u, v, w = rng.normal(size=3), rng.normal(size=4), rng.normal(size=5)
    T = rank_one(u, v, w)
    uvT = np.outer(u, v)
    for k in range(5):
        # slice T[:, :, k] = w[k] * u v^T
        assert np.allclose(T[:, :, k], w[k] * uvT)
    print("every slice T[:, :, k] equals w[k] * u v^T  OK")
    print("rank of the 3x20 unfolding of a rank-one tensor:", my_rank(T.reshape(3, -1)))
