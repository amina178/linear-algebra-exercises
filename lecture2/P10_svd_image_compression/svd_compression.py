"""Lecture 2, P10 (Homework): Image compression with the SVD.

Usage:  python svd_compression.py            (synthetic image)
        python svd_compression.py photo.png  (your own picture)
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)  # random number generator for test data


def load_image():
    """Grayscale image as a 2D array A (m x n)."""
    if len(sys.argv) > 1:
        img = plt.imread(sys.argv[1]).astype(float)
        return img[..., :3].mean(axis=2) if img.ndim == 3 else img
    # synthetic image: sin(x) cos(y) + x/10 on a 200 x 300 grid, plus some noise
    x = np.linspace(0, 4 * np.pi, 300)
    y = np.linspace(0, 4 * np.pi, 200)
    Xg, Yg = np.meshgrid(x, y)            # both of shape 200 x 300
    return np.sin(Xg) * np.cos(Yg) + Xg / 10 + 0.1 * rng.normal(size=Xg.shape)


def rank_k(U, s, Vt, k):
    """A_k = sigma_1 u_1 v_1^T + ... + sigma_k u_k v_k^T (Theorem 11.7)."""
    return U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]
    # equivalently: (U[:, :k] * s[:k]) @ Vt[:k]  -- scales the columns, no diag matrix


if __name__ == "__main__":
    A = load_image()
    m, n = A.shape
    print(f"image size: {m} x {n}")

    U, s, Vt = np.linalg.svd(A, full_matrices=False)

    # --- 1. singular values on a log scale ----------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(np.arange(1, len(s) + 1), s, ".-")
    ax.set_xlabel("index i")
    ax.set_ylabel("singular value σᵢ (log scale)")
    ax.set_title("Singular values of the image")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig("singular_values.png", dpi=120)
    print("first 6 singular values:", np.round(s[:6], 2))
    print(f"sigma_3 / sigma_1 = {s[2] / s[0]:.4f},  sigma_50 / sigma_1 = {s[49] / s[0]:.4f}")

    # --- 2. rank-k approximations -------------------------------------------
    ks = [1, 5, 20, 50]
    fig, axes = plt.subplots(1, len(ks) + 1, figsize=(18, 3.6))
    axes[0].imshow(A, cmap="gray")
    axes[0].set_title("original")
    print(f"\n{'k':>3s} {'||A - A_k||_F':>14s} {'sqrt(sum s_i^2, i>k)':>22s} {'storage ratio':>14s}")
    for ax, k in zip(axes[1:], ks):
        Ak = rank_k(U, s, Vt, k)
        err = np.linalg.norm(A - Ak)                 # Frobenius norm (default)
        predicted = np.sqrt(np.sum(s[k:] ** 2))      # Eckart-Young
        ratio = k * (m + n + 1) / (m * n)            # k vectors u, k vectors v, k numbers sigma
        print(f"{k:3d} {err:14.4f} {predicted:22.4f} {ratio:14.4f}")
        assert np.isclose(err, predicted)
        ax.imshow(Ak, cmap="gray")
        ax.set_title(f"k = {k}  ({ratio:.1%} of storage)")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig("rank_k_approximations.png", dpi=110)

    # --- 3. norms via singular values ----------------------------------------
    spec = np.linalg.norm(A, 2)
    fro2 = np.linalg.norm(A, "fro") ** 2
    print(f"\n||A||_2   = {spec:.6f}   sigma_1      = {s[0]:.6f}")
    print(f"||A||_F^2 = {fro2:.6f}   sum sigma_i^2 = {np.sum(s**2):.6f}")
    assert np.isclose(spec, s[0]) and np.isclose(fro2, np.sum(s**2))
    print("Saved singular_values.png and rank_k_approximations.png")
