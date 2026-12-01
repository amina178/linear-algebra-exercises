"""Lecture 1, P6 (Homework): Visualizing linear transformations.

Draws the unit square, a grid and the letter F before and after a 2x2 matrix A
(as in Figure 2), and checks that the shoelace area of the image of the unit
square equals det(A), including the sign.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")  # render to files, no window needed
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)  # random number generator for test matrices

# Shapes are stored as arrays with ONE POINT PER ROW (shape k x 2).
# The image of all points under A is then  P @ A.T   (row i of P @ A.T = A @ P[i]).
SQUARE = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)  # counterclockwise
LETTER_F = np.array([(0.2, 0.1), (0.4, 0.1), (0.4, 0.45), (0.65, 0.45), (0.65, 0.6),
                     (0.4, 0.6), (0.4, 0.75), (0.8, 0.75), (0.8, 0.9), (0.2, 0.9)])


def closed(P):
    """Repeat the first point at the end so that plt.plot draws a closed polygon."""
    return np.vstack([P, P[:1]])


def grid_lines(k=4):
    """Return a list of segments (2x2 arrays) for the interior grid lines of the unit square."""
    segs = []
    for t in np.linspace(0, 1, k + 1)[1:-1]:
        segs.append(np.array([[t, 0], [t, 1]]))  # vertical line x = t
        segs.append(np.array([[0, t], [1, t]]))  # horizontal line y = t
    return segs


def plot_transformation(A, ax=None, title=None):
    """Draw the unit square, a grid and the letter F, before and after A."""
    A = np.asarray(A, dtype=float)
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4))

    # --- before: dashed square, light grid, gray F --------------------------
    ax.plot(*closed(SQUARE).T, "k--", lw=1)
    for s in grid_lines():
        ax.plot(*s.T, color="0.85", lw=0.8)
    ax.fill(*LETTER_F.T, color="0.6", alpha=0.6)

    # --- after: blue parallelogram, transformed grid, orange F --------------
    img = SQUARE @ A.T
    ax.fill(*img.T, color="tab:blue", alpha=0.15)
    ax.plot(*closed(img).T, color="tab:blue", lw=1.5)
    for s in grid_lines():
        ax.plot(*(s @ A.T).T, color="tab:blue", lw=0.6, alpha=0.6)
    ax.fill(*(LETTER_F @ A.T).T, color="tab:orange", alpha=0.85)

    # --- arrows T(e1) (red) and T(e2) (green) = the columns of A ------------
    for col, color in [(A[:, 0], "tab:red"), (A[:, 1], "tab:green")]:
        ax.annotate("", xy=col, xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color=color, lw=2))

    # --- cosmetics ----------------------------------------------------------
    pts = np.vstack([SQUARE, img])
    lo, hi = pts.min() - 0.3, pts.max() + 0.3
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_title(title or f"A = {A.tolist()}", fontsize=9)
    return ax


def shoelace_area(P):
    """Signed area of a polygon with corners P[0], ..., P[k-1] (one per row).

    1/2 * sum_i (x_i y_{i+1} - x_{i+1} y_i), indices taken cyclically.
    Positive for counterclockwise order, negative for clockwise.
    """
    x, y = P[:, 0], P[:, 1]
    x_next, y_next = np.roll(x, -1), np.roll(y, -1)  # (x_{i+1}, y_{i+1}), wrapping around
    return 0.5 * np.sum(x * y_next - x_next * y)


MATRICES = {
    "(a) stretch  T(x,y)=(2x, y)":      [[2, 0], [0, 1]],
    "(b) rotation 90°  T(x,y)=(-y, x)": [[0, -1], [1, 0]],
    "(c) reflection  T(x,y)=(x, -y)":   [[1, 0], [0, -1]],
    "(d) shear  T(x,y)=(x+y, y)":       [[1, 1], [0, 1]],
    "singular [[1,2],[2,4]]":           [[1, 2], [2, 4]],
    "Figure 4 [[3,1],[1,2]]":           [[3, 1], [1, 2]],
}

if __name__ == "__main__":
    # Figure 2 (four panels) + the singular matrix + the matrix of Figure 4
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, (name, A) in zip(axes.ravel(), MATRICES.items()):
        plot_transformation(A, ax, name)
    fig.tight_layout()
    fig.savefig("transformations.png", dpi=120)
    print("Saved transformations.png\n")

    # Shoelace area of the image of the unit square vs det(A)
    print(f"{'matrix':36s} {'shoelace':>9s} {'det(A)':>9s}")
    for name, A in MATRICES.items():
        A = np.array(A, dtype=float)
        area = shoelace_area(SQUARE @ A.T)
        det = np.linalg.det(A)  # NumPy only used to CHECK the result
        print(f"{name:36s} {area:9.4f} {det:9.4f}")
        assert np.isclose(area, det)

    # Bonus: random matrices
    for _ in range(100):
        A = rng.normal(size=(2, 2))
        assert np.isclose(shoelace_area(SQUARE @ A.T), np.linalg.det(A))
    print("\nshoelace area == det(A) for all matrices above and 100 random ones  OK")
