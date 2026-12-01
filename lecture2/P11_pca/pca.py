"""Lecture 2, P11 (Homework): Principal component analysis."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)  # random number generator for test data


def pca_eigh(Xc):
    """Principal components as eigenvectors of S = X^T X / N, sorted by decreasing eigenvalue."""
    N = Xc.shape[0]
    S = Xc.T @ Xc / N
    lam, Q = np.linalg.eigh(S)          # eigh: increasing order, orthonormal columns
    order = np.argsort(lam)[::-1]       # we want lambda_1 >= lambda_2 >= ...
    return lam[order], Q[:, order]


def pca_svd(Xc):
    """Principal components as right singular vectors of X; lambda_i = sigma_i^2 / N."""
    N = Xc.shape[0]
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)  # s already decreasing
    return s**2 / N, Vt.T


def same_up_to_sign(Q1, Q2):
    """Each column of Q1 equals +- the corresponding column of Q2."""
    return all(np.allclose(a, b) or np.allclose(a, -b) for a, b in zip(Q1.T, Q2.T))


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)

    # --- data ---------------------------------------------------------------
    C = np.array([[3.0, 1.5], [1.5, 1.0]])           # covariance matrix
    X = rng.multivariate_normal([2, -1], C, size=500)
    N = X.shape[0]
    mean = X.mean(axis=0)
    Xc = X - mean                                    # center the data

    # --- 1. two ways to compute the principal components --------------------
    lam, Q = pca_eigh(Xc)
    lam_svd, Q_svd = pca_svd(Xc)
    print("eigenvalues of S:        ", lam)
    print("sigma_i^2 / N from SVD:  ", lam_svd)
    print("principal directions (columns):\n", Q)
    assert np.allclose(lam, lam_svd)
    assert same_up_to_sign(Q, Q_svd)
    print("eigh and SVD agree (eigenvectors up to sign)  OK")

    lam_C, Q_C = np.linalg.eigh(C)
    lam_C, Q_C = lam_C[::-1], Q_C[:, ::-1]
    print("\ntrue C: eigenvalues", lam_C, " eigenvectors\n", Q_C)
    angle = np.degrees(np.arccos(abs(Q[:, 0] @ Q_C[:, 0])))
    print(f"angle between first PC of the data and of C: {angle:.2f} degrees")

    explained = lam[0] / lam.sum()
    print(f"\nfirst principal component explains {explained:.1%} of the variance")

    # --- 2. projection onto the first principal component -------------------
    q1 = Q[:, 0]
    coords = Xc @ q1                                 # coordinate along q1
    X_proj = mean + np.outer(coords, q1)             # projected points (back in R^2)
    recon_err = np.mean(np.sum((X - X_proj) ** 2, axis=1))
    print(f"average reconstruction error = {recon_err:.6f},  lambda_2 = {lam[1]:.6f}")
    assert np.isclose(recon_err, lam[1])

    # --- plot ---------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    ax.scatter(X[:, 0], X[:, 1], s=6, alpha=0.4, label="data")
    for i, color in enumerate(["tab:red", "tab:green"]):
        d = np.sqrt(lam[i]) * Q[:, i]                # direction scaled by sqrt(lambda_i)
        for sign in (1, -1):                         # arrows in both directions: +-d
            ax.annotate("", xy=mean + sign * d, xytext=mean, zorder=5,
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=2.5,
                                        mutation_scale=15))
        ax.plot([], [], color=color, label=f"q{i+1} · √λ{i+1}  (λ{i+1}={lam[i]:.2f})")
    ax.set_aspect("equal")
    ax.set_title(f"Data and principal directions (PC1 explains {explained:.0%})")
    ax.legend()

    ax = axes[1]
    ax.scatter(X[:, 0], X[:, 1], s=6, alpha=0.2, color="gray", label="data")
    ax.scatter(X_proj[:, 0], X_proj[:, 1], s=6, color="tab:red", label="projection on PC1")
    for i in range(0, N, 25):                        # a few projection segments
        ax.plot([X[i, 0], X_proj[i, 0]], [X[i, 1], X_proj[i, 1]], "k-", lw=0.5, alpha=0.5)
    ax.set_aspect("equal")
    ax.set_title(f"Projection onto PC1, mean squared error = {recon_err:.3f} = λ2")
    ax.legend()
    fig.tight_layout()
    fig.savefig("pca_2d.png", dpi=120)

    # --- 3. data in R^10 close to a 2-dimensional subspace -------------------
    X10 = rng.normal(size=(500, 2)) @ rng.normal(size=(2, 10))
    X10 = X10 + 0.05 * rng.normal(size=(500, 10))    # small noise
    lam10, _ = pca_eigh(X10 - X10.mean(axis=0))
    print("\n10 eigenvalues of the covariance matrix:\n", lam10)
    print(f"first two explain {lam10[:2].sum() / lam10.sum():.4%} of the variance")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(np.arange(1, 11), lam10, "o-")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("index i")
    ax.set_ylabel("eigenvalue λᵢ (log scale)")
    ax.set_title("Scree plot: data in R¹⁰ near a 2-dim subspace")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig("scree_10d.png", dpi=120)
    print("Saved pca_2d.png and scree_10d.png")
