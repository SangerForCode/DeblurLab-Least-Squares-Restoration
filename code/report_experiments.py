"""
Experiments and figures for the report (uses the QR-based solver in deblur.py).

Run:  python report_experiments.py
Output: ../report/figures/*.png and the numbers printed below.
"""

import os

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

from deblur import load_image, motion_blur_matrix, naive_least_squares, tikhonov_qr, rel_error
import deblur

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
FIG = os.path.join(ROOT, "report", "figures")
os.makedirs(FIG, exist_ok=True)

CHART = os.path.join(ROOT, "test_images", "test_chart.png")
TESTS = [
    # name, image file, width n, blur length L, noise std
    ("chart", CHART, 360, 15, 0.01),
    ("logo", os.path.join(ROOT, "BITS_Pilani-Logo.svg.webp"), 240, 15, 0.01),
    # supply your own portrait photographs (not included in this repository)
    ("portrait1", os.path.join(ROOT, "portrait_1.jpg"), 240, 11, 0.005),
    ("portrait2", os.path.join(ROOT, "portrait_2.png"), 240, 11, 0.005),
]
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1]
SEED = 742


# ---------------- Synthetic test chart: text in several fonts + simple shapes ----------------
def make_test_chart(path):
    W, H = 720, 480
    img = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(img)
    font = lambda name, size: ImageFont.truetype(os.path.join("C:/Windows/Fonts", name), size)

    d.text((24, 16), "Linear Algebra", font=font("georgiab.ttf", 64), fill=0)
    d.text((28, 100), "LAA  MAC F211", font=font("arialbd.ttf", 44), fill=40)
    d.text((28, 160), "Linear Algebra and Its Applications", font=font("ariali.ttf", 30), fill=0)
    d.text((28, 205), "BITS PILANI ITS MAGIC", font=font("courbd.ttf", 24), fill=0)
    d.text((28, 245), "Shape 1   Shape 2   Shape 3   Shape 4", font=font("comic.ttf", 24), fill=60)

    y0, s = 300, 140
    d.rectangle((40, y0, 40 + s, y0 + s), fill=30)                                   # square
    d.ellipse((215, y0, 215 + s, y0 + s), outline=0, width=10)                       # ring
    d.polygon([(390 + s / 2, y0), (390, y0 + s), (390 + s, y0 + s)], fill=90)       # triangle
    for k in range(7):                                                              # bar pattern
        d.rectangle((565 + 20 * k, y0, 565 + 20 * k + 9, y0 + s), fill=0)
    img.save(path)


def psnr(X_hat, X):
    return 10 * np.log10(1.0 / np.mean((np.clip(X_hat, 0, 1) - X) ** 2))


def show(ax, img, title):
    ax.imshow(np.clip(img, 0, 1), cmap="gray", vmin=0, vmax=1)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def experiment(name, path, width, L, noise):
    deblur.WIDTH = width
    X = load_image(path)
    m, n = X.shape
    A = motion_blur_matrix(n, L)
    B = X @ A.T + noise * np.random.default_rng(SEED).standard_normal((m, n))
    s = np.linalg.svd(A, compute_uv=False)
    X_naive = naive_least_squares(A, B)

    print(f"\n=== {name}: {m}x{n}, L={L}, noise={noise} ===")
    print(f"sigma_max={s[0]:.4e} sigma_min={s[-1]:.4e} cond={s[0] / s[-1]:.4e}")
    print(f"{'':20s}{'rel.err':>9s}{'PSNR':>8s}")
    print(f"{'blurred':20s}{rel_error(B, X):>9.4f}{psnr(B, X):>8.2f}")
    print(f"{'naive':20s}{rel_error(X_naive, X):>9.4f}{psnr(X_naive, X):>8.2f}")

    results = {}
    for lam in LAMBDAS:
        results[lam] = tikhonov_qr(A, B, lam)
        print(f"{'lambda=%g' % lam:20s}{rel_error(results[lam], X):>9.4f}{psnr(results[lam], X):>8.2f}")

    grid = np.logspace(-6, 0, 37)
    errs = np.array([rel_error(tikhonov_qr(A, B, l), X) for l in grid])
    best = grid[np.argmin(errs)]
    X_best = tikhonov_qr(A, B, best)
    print(f"{'best lambda=%.2e' % best:20s}{rel_error(X_best, X):>9.4f}{psnr(X_best, X):>8.2f}")

    fig, ax = plt.subplots(2, 2, figsize=(8, 8 * m / n * 1.05 + 0.6))
    show(ax[0, 0], X, "(a) Original")
    show(ax[0, 1], B, f"(b) Blurred ($L$={L}) + noise ($\\sigma$={noise})")
    show(ax[1, 0], X_naive, f"(c) Naive least squares, err = {rel_error(X_naive, X):.2f}")
    show(ax[1, 1], X_best, f"(d) Tikhonov, $\\lambda$ = {best:.1e}, err = {rel_error(X_best, X):.2f}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"{name}_comparison.png"), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(1, len(LAMBDAS), figsize=(3 * len(LAMBDAS), 3.2 * m / n + 0.4))
    for a, lam in zip(ax, LAMBDAS):
        show(a, results[lam], f"$\\lambda$ = {lam:g}, err = {rel_error(results[lam], X):.3f}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"{name}_lambda_effect.png"), dpi=200)
    plt.close(fig)

    return {"s": s, "grid": grid, "errs": errs, "best": best}


def scan(path, width):
    """Optimal-lambda PSNR gain for several blur lengths and noise levels."""
    deblur.WIDTH = width
    X = load_image(path)
    m, n = X.shape
    grid = np.logspace(-6, 0, 25)
    print(f"\n=== scan on {os.path.basename(path)} ({m}x{n}) ===")
    print(f"{'L':>4s}{'noise':>8s}{'PSNR blur':>11s}{'best lam':>10s}{'PSNR best':>11s}{'gain':>8s}")
    for L in (9, 15, 21):
        A = motion_blur_matrix(n, L)
        for noise in (0.001, 0.005, 0.01, 0.02):
            B = X @ A.T + noise * np.random.default_rng(SEED).standard_normal((m, n))
            ps = [psnr(tikhonov_qr(A, B, l), X) for l in grid]
            i = int(np.argmax(ps))
            print(f"{L:>4d}{noise:>8g}{psnr(B, X):>11.2f}{grid[i]:>10.1e}{ps[i]:>11.2f}{ps[i] - psnr(B, X):>+8.2f}")


def example3():
    """Worked example 3 of Chapter 1: an ill-conditioned 2x2 system with and without regularization."""
    A = np.array([[1, 1], [1, 1.001]])
    print("\n=== Example 3 ===")
    print("cond(A) =", np.linalg.cond(A))
    for b in (np.array([2, 2.001]), np.array([2, 2.002])):
        x = np.linalg.solve(A, b)
        xr = np.linalg.solve(A.T @ A + 0.01 * np.eye(2), A.T @ b)
        print(f"b={b}: exact x={x}, Tikhonov(0.01) x={xr}")


def main():
    make_test_chart(CHART)
    out = {name: experiment(name, *args) for name, *args in TESTS}
    labels = {"chart": "text chart", "logo": "BITS logo", "portrait1": "portrait 1", "portrait2": "portrait 2"}

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for name, r in out.items():
        ax.semilogy(r["s"], ".", markersize=3, label=f"{labels[name]} ($n$={len(r['s'])}, $L$={dict((t[0], t[3]) for t in TESTS)[name]})")
    ax.set_xlabel("index $i$")
    ax.set_ylabel("singular value $\\sigma_i$")
    ax.set_title("Singular values of the motion-blur matrices $A$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "singular_values.png"), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for name, r in out.items():
        ax.loglog(r["grid"], r["errs"], "o-", markersize=3, label=labels[name])
        ax.axvline(r["best"], ls=":", color=ax.lines[-1].get_color())
    ax.set_xlabel("$\\lambda$")
    ax.set_ylabel("relative error")
    ax.set_title("Reconstruction error vs regularization parameter")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "error_vs_lambda.png"), dpi=200)
    plt.close(fig)

    scan(TESTS[1][1], 240)
    example3()


if __name__ == "__main__":
    main()
