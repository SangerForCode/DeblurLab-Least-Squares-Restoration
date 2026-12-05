"""
Least Squares in Image Deblurring and Restoration
MAC F211 - Linear Algebra and Its Applications
Ayush Sanger ([withheld])

Model: horizontal motion blur acts on each row of the image independently,
so the blurred image is  B = X A^T + E,  where A is an n x n banded blur matrix.
Each row x of X is recovered by solving a least-squares problem.

Usage:
    python deblur.py                 # uses a generated text image (placeholder)
    python deblur.py my_photo.jpg    # uses a supplied photo
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------- Experiment parameters ----------------
WIDTH = 240                               # image width after resizing (n = number of columns)
BLUR_LEN = 15                             # length of the motion blur in pixels
NOISE_STD = 0.01                          # standard deviation of the added Gaussian noise
LAMBDAS = [1e-4, 1e-3, 1e-2, 5e-2, 1e-1]  # regularization parameters to compare
SEED = 742                                # random seed, so the results are reproducible


# ---------------- Step 1: load the image as a grayscale matrix X with values in [0, 1] ----------------
def load_image(path=None):
    if path is not None:
        img = Image.open(path).convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", img.size, (255, 255, 255, 255)), img).convert("L")
    else:
        # Placeholder: draw some text on a white background
        img = Image.new("L", (480, 200), color=255)
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default(size=40)
        draw.text((20, 30), "MAC F211", fill=0, font=font)
        draw.text((20, 110), "BITS GOA 2026", fill=0, font=font)
    h = int(img.height * WIDTH / img.width)
    img = img.resize((WIDTH, h))
    return np.asarray(img, dtype=float) / 255.0


# ---------------- Step 2: build the n x n motion blur matrix A ----------------
def motion_blur_matrix(n, L):
    """Each output pixel is the average of the L pixels centred on it (zero boundary)."""
    A = np.zeros((n, n))
    half = L // 2
    for i in range(n):
        for j in range(max(0, i - half), min(n, i - half + L)):
            A[i, j] = 1.0 / L
    return A


# ---------------- Step 3: least-squares solvers ----------------
def naive_least_squares(A, B):
    """Solve min ||A x - b|| for every row b of B (no regularization)."""
    Xt, *_ = np.linalg.lstsq(A, B.T, rcond=None)
    return Xt.T


def tikhonov_qr(A, B, lam):
    """
    Solve min ||A x - b||^2 + lam ||x||^2 for every row b of B.
    This equals the ordinary least-squares problem
        [ A          ] x  ~  [ b ]
        [ sqrt(lam) I]       [ 0 ]
    solved using the QR factorization  M = Q R  ->  R x = Q^T rhs.
    """
    n = A.shape[1]
    M = np.vstack([A, np.sqrt(lam) * np.eye(n)])            # stacked (2n x n) matrix
    rhs = np.vstack([B.T, np.zeros((n, B.shape[0]))])       # stacked right-hand sides
    Q, R = np.linalg.qr(M)                                  # reduced QR: Q is 2n x n, R is n x n
    Xt = np.linalg.solve(R, Q.T @ rhs)                      # back substitution
    return Xt.T


def rel_error(X_hat, X):
    return np.linalg.norm(X_hat - X) / np.linalg.norm(X)


# ---------------- Main experiment ----------------
def main():
    path = sys.argv[1] if len(sys.argv) > 1 else None
    rng = np.random.default_rng(SEED)

    X = load_image(path)
    m, n = X.shape
    A = motion_blur_matrix(n, BLUR_LEN)

    # Blurred and noisy observation  B = X A^T + E
    B = X @ A.T + NOISE_STD * rng.standard_normal((m, n))

    # Conditioning of A via its singular values
    s = np.linalg.svd(A, compute_uv=False)
    print(f"Image size: {m} x {n},  blur length L = {BLUR_LEN},  noise std = {NOISE_STD}")
    print(f"Largest singular value  = {s[0]:.4e}")
    print(f"Smallest singular value = {s[-1]:.4e}")
    print(f"Condition number of A   = {s[0] / s[-1]:.4e}")

    # Naive (unregularized) least squares
    X_naive = naive_least_squares(A, B)
    print(f"\nRelative error, blurred image      : {rel_error(B, X):.4f}")
    print(f"Relative error, naive least squares: {rel_error(X_naive, X):.4f}")

    # Tikhonov least squares for several lambdas
    print("\n lambda     relative error")
    results = {}
    for lam in LAMBDAS:
        X_lam = tikhonov_qr(A, B, lam)
        results[lam] = X_lam
        print(f" {lam:<9g}  {rel_error(X_lam, X):.4f}")
    best = min(results, key=lambda l: rel_error(results[l], X))
    print(f"\nBest lambda: {best:g}")

    # ---------------- Figures ----------------
    def show(ax, img, title):
        ax.imshow(np.clip(img, 0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    # Fig 1: original vs blurred vs naive vs best regularized
    fig, axes = plt.subplots(2, 2, figsize=(9, 5))
    show(axes[0, 0], X, "(a) Original")
    show(axes[0, 1], B, f"(b) Blurred (L={BLUR_LEN}) + noise")
    show(axes[1, 0], X_naive, f"(c) Naive least squares (err={rel_error(X_naive, X):.2f})")
    show(axes[1, 1], results[best],
         f"(d) Tikhonov, $\\lambda$={best:g} (err={rel_error(results[best], X):.2f})")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig1_comparison.png"), dpi=200)

    # Fig 2: singular values of A
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.semilogy(s, ".", markersize=3)
    ax.set_xlabel("index i")
    ax.set_ylabel("singular value $\\sigma_i$")
    ax.set_title("Singular values of the blur matrix A")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_singular_values.png"), dpi=200)

    # Fig 3: effect of lambda
    fig, axes = plt.subplots(1, len(LAMBDAS), figsize=(3 * len(LAMBDAS), 2.2))
    for ax, lam in zip(axes, LAMBDAS):
        show(ax, results[lam], f"$\\lambda$={lam:g}, err={rel_error(results[lam], X):.2f}")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig3_lambda_effect.png"), dpi=200)

    # Fig 4: error vs lambda
    lam_grid = np.logspace(-6, 0, 30)
    errs = [rel_error(tikhonov_qr(A, B, l), X) for l in lam_grid]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.semilogx(lam_grid, errs, "o-", markersize=3)
    ax.set_xlabel("$\\lambda$")
    ax.set_ylabel("relative error")
    ax.set_title("Reconstruction error vs regularization parameter")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig4_error_vs_lambda.png"), dpi=200)

    print(f"\nFigures saved in: {os.path.abspath(OUT_DIR)}")


if __name__ == "__main__":
    main()
