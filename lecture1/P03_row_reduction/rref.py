"""Lecture 1, P3 (Homework): Row reduction.

Reduced row echelon form (RREF) with partial pivoting, and the functions
rank, null_space_basis and col_space_basis built on top of it.
"""
import numpy as np

rng = np.random.default_rng(0)  # random number generator for test matrices


def rref(A, tol=1e-10):
    """Return (R, pivots): the RREF of A and the list of pivot columns."""
    R = np.array(A, dtype=float)  # work on a copy of A
    m, n = R.shape
    pivots = []
    r = 0  # row where the next pivot will be placed

    for c in range(n):  # go through the columns from left to right
        if r == m:      # every row already has a pivot -> nothing left to do
            break

        # Partial pivoting: among rows r, r+1, ..., m-1 pick the entry of
        # column c with the largest absolute value.
        p = r + np.argmax(np.abs(R[r:, c]))
        if abs(R[p, c]) < tol:
            # Column is (numerically) zero below row r -> no pivot, free variable.
            R[r:, c] = 0.0  # clean up tiny rounding noise
            continue

        # Swap the pivot row into position r (fancy indexing swaps whole rows).
        R[[r, p]] = R[[p, r]]

        # Scale row r so that the pivot becomes exactly 1.
        R[r] = R[r] / R[r, c]

        # Eliminate column c in ALL other rows (above and below) -> "reduced" form.
        for i in range(m):
            if i != r:
                R[i] = R[i] - R[i, c] * R[r]

        pivots.append(c)
        r += 1

    return R, pivots


def rank(A, tol=1e-10):
    """Rank = number of pivots of the RREF."""
    _, pivots = rref(A, tol)
    return len(pivots)


def null_space_basis(A, tol=1e-10):
    """One basis vector of null(A) for every free variable (proof of rank-nullity).

    For a free column f we set x_f = 1, all other free variables 0, and read off
    the pivot variables from the RREF: x_{p_i} = -R[i, f].
    """
    R, pivots = rref(A, tol)
    n = R.shape[1]
    free = [c for c in range(n) if c not in pivots]
    basis = []
    for f in free:
        v = np.zeros(n)
        v[f] = 1.0
        for i, p in enumerate(pivots):
            v[p] = -R[i, f]
        basis.append(v)
    return basis


def col_space_basis(A, tol=1e-10):
    """Pivot columns of the ORIGINAL matrix A form a basis of col(A) (Theorem 7.2)."""
    A = np.asarray(A, dtype=float)
    _, pivots = rref(A, tol)
    return [A[:, c] for c in pivots]


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)

    # --- Test 1: example from the exercise -------------------------------
    A = np.array([[1, 2, -1],
                  [3, -1, 4]])
    R, piv = rref(A)
    print("RREF of A:\n", R, "\npivots:", piv)
    assert np.allclose(R, [[1, 0, 1], [0, 1, -1]]) and piv == [0, 1]

    # --- Test 2: matrix F of Example 6.31 --------------------------------
    F = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    R, piv = rref(F)
    print("\nRREF of F:\n", R, "\npivots:", piv)
    assert np.allclose(R, [[1, 0, -1], [0, 1, 2], [0, 0, 0]])

    # --- Test 3: 20 random 5x7 matrices -----------------------------------
    for _ in range(20):
        A = rng.normal(size=(5, 7))
        N = null_space_basis(A)
        assert all(np.allclose(A @ v, 0) for v in N)          # A v = 0
        assert rank(A) + len(N) == 7                           # rank-nullity
        assert rank(A) == np.linalg.matrix_rank(A)             # agrees with NumPy
        # pivot columns of A really span col(A): same rank as A
        assert np.linalg.matrix_rank(np.column_stack(col_space_basis(A))) == rank(A)
    print("\n20 random 5x7 matrices: A@v ~ 0, rank + nullity = 7, rank == matrix_rank  OK")

    # --- Test 4: a 6x8 matrix of rank 4 -----------------------------------
    A = rng.normal(size=(6, 4)) @ rng.normal(size=(4, 8))
    N = null_space_basis(A)
    print(f"\n6x8 product of 6x4 and 4x8: rank = {rank(A)}, dim null = {len(N)}")
    assert rank(A) == 4 and len(N) == 4
    assert all(np.allclose(A @ v, 0) for v in N)
    print("All checks passed.")
