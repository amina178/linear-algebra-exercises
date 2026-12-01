"""Lecture 1, P12 (Homework): Dual bases and interpolation.

dual_basis(P) returns the rows r_1, ..., r_n of P^{-1}: by Proposition 8.7 they
are the dual basis functionals of the columns b_1, ..., b_n of P, r_i b_j = delta_ij.
The inverse is computed with our own Gauss-Jordan elimination; np.linalg is
used only to check the results.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)  # random number generator for test matrices


def inverse(A, tol=1e-12):
    """Gauss-Jordan with partial pivoting on the block matrix (A | I)."""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    M = np.hstack([A, np.eye(n)])
    col_scale = np.abs(A).max(axis=0)                 # size of each column of A
    for c in range(n):
        p = c + np.argmax(np.abs(M[c:, c]))          # partial pivoting
        # relative test: compare the pivot with the size of its column in A
        # (Vandermonde columns t^j have very different sizes, e.g. 1 vs 5^20)
        if abs(M[p, c]) < tol * col_scale[c]:
            raise np.linalg.LinAlgError("matrix is singular")
        M[[c, p]] = M[[p, c]]
        M[c] /= M[c, c]
        for i in range(n):
            if i != c:
                M[i] -= M[i, c] * M[c]
    return M[:, n:]                                   # right block = A^{-1}


def dual_basis(P):
    """Rows r_1..r_n of the dual basis of the columns of the invertible matrix P."""
    return inverse(P)  # row i of P^{-1} is the functional r_i


def vandermonde(t, d):
    """V[k, j] = t_k ** j : row k is the evaluation functional p -> p(t_k)."""
    t = np.asarray(t, dtype=float)
    return t[:, None] ** np.arange(d + 1)[None, :]


def poly_eval(coeffs, x):
    """Evaluate a0 + a1 x + ... + ad x^d with Horner's scheme."""
    y = np.zeros_like(x, dtype=float)
    for a in coeffs[::-1]:
        y = y * x + a
    return y


def interpolate(f, nodes):
    """Coefficients of p = sum_k f(t_k) L_k, where L_k are the columns of V^{-1}."""
    V = vandermonde(nodes, len(nodes) - 1)
    L = inverse(V)                 # column k = coefficient vector of L_k
    return L @ f(nodes)            # sum_k f(t_k) * (column k)


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)

    # --- 1. Dual basis of a random invertible 5x5 matrix -------------------
    P = rng.normal(size=(5, 5))
    Rws = dual_basis(P)
    assert np.allclose(Rws @ P, np.eye(5))           # matrix of all values r_i b_j = I
    x = rng.normal(size=5)
    coords = Rws @ x                                  # r_i x = i-th coordinate of x
    assert np.allclose(P @ coords, x)                 # x = sum_i (r_i x) b_i
    assert np.allclose(Rws, np.linalg.inv(P))
    print("Dual basis: [r_i b_j] = I and x = sum (r_i x) b_i   OK")

    # --- 2. Lagrange polynomials for the nodes -1, 0, 1 --------------------
    V = vandermonde([-1, 0, 1], 2)
    print("\nVandermonde matrix V for nodes -1, 0, 1:\n", V)
    Linv = inverse(V)
    print("Columns of V^{-1} = coefficients (1, x, x^2) of L_-1, L_0, L_1:\n", Linv)
    # Example 8.9: L_-1 = x(x-1)/2, L_0 = 1 - x^2, L_1 = x(x+1)/2
    expected = np.array([[0, -0.5, 0.5],   # L_-1
                         [1, 0, -1],       # L_0
                         [0, 0.5, 0.5]]).T # L_1   (as columns)
    assert np.allclose(Linv, expected)
    print("matches Example 8.9  OK")
    # example from the notes: values 1, 2, 5 -> 2 + 2x + x^2
    print("p with p(-1)=1, p(0)=2, p(1)=5:", Linv @ np.array([1, 2, 5]))

    # --- 3. Interpolation and Runge's phenomenon ---------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    f1 = lambda t: np.sin(3 * t)
    nodes1 = np.linspace(-1, 1, 9)
    c1 = interpolate(f1, nodes1)
    xs = np.linspace(-1, 1, 500)
    err1 = np.abs(poly_eval(c1, xs) - f1(xs)).max()
    axes[0].plot(xs, f1(xs), label="f(t) = sin(3t)", lw=2)
    axes[0].plot(xs, poly_eval(c1, xs), "--", label="interpolant p (deg 8)")
    axes[0].plot(nodes1, f1(nodes1), "ko", ms=4, label="nodes")
    axes[0].set_title(f"9 equally spaced nodes on [-1, 1], max error {err1:.1e}")
    axes[0].legend()

    f2 = lambda t: 1 / (1 + t**2)
    nodes2 = np.linspace(-5, 5, 21)
    c2 = interpolate(f2, nodes2)
    xs = np.linspace(-5, 5, 1000)
    err2 = np.abs(poly_eval(c2, xs) - f2(xs)).max()
    axes[1].plot(xs, f2(xs), label="f(t) = 1/(1+t²)", lw=2)
    axes[1].plot(xs, poly_eval(c2, xs), "--", label="interpolant p (deg 20)")
    axes[1].plot(nodes2, f2(nodes2), "ko", ms=4, label="nodes")
    axes[1].set_ylim(-2, 2)  # the interpolant shoots far outside near the ends
    axes[1].set_title(f"21 equally spaced nodes on [-5, 5], max error {err2:.1e}")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig("interpolation.png", dpi=120)
    print(f"\nsin(3t), 9 nodes:       max |f - p| = {err1:.2e}")
    print(f"1/(1+t^2), 21 nodes:    max |f - p| = {err2:.2e}  (Runge's phenomenon)")
    print("Saved interpolation.png")
