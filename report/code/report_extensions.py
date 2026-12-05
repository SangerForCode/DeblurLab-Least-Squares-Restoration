import os

import numpy as np
import matplotlib.pyplot as plt

from restore import SeparableTikhonov, gaussian_blur_matrix, load_image, psnr, rel_error

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIG = os.path.join(ROOT, "report", "figures")
CHART = os.path.join(ROOT, "test_images", "test_chart.png")
PORTRAIT2 = os.path.join(ROOT, "portrait_2.png")  # supply your own photograph
LAMBDAS = np.logspace(-6, 0, 61)
SEED = 742


def show(ax, X, title):
    ax.imshow(np.clip(X, 0, 1), cmap="gray", vmin=0, vmax=1)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def out_of_focus(name, path, width, s=2.0, noise=0.005):
    X = load_image(path, width)
    m, n = X.shape
    op = SeparableTikhonov(gaussian_blur_matrix(m, s), gaussian_blur_matrix(n, s))
    B = op.apply(X) + noise * np.random.default_rng(SEED).standard_normal((m, n))
    Bhat = op.to_spectral(B)
    errs = op.error_curve(Bhat, X, LAMBDAS)
    lam = LAMBDAS[np.argmin(errs)]
    X_naive = op.solve(Bhat, 0)
    X_reg = op.solve(Bhat, lam)

    print("\n" + name, f"cond = {op.cond():.2e}, best lambda = {lam:.2e}")
    for label, Z in (("blurred", B), ("naive", X_naive), ("tikhonov", X_reg)):
        print(f"{label}: err {rel_error(Z, X):.4f}, PSNR {psnr(Z, X):.2f}")

    e = rel_error(X_naive, X)
    e_text = f"{e:.2f}" if e < 100 else f"{e:.1e}"
    fig, ax = plt.subplots(2, 2, figsize=(8, 8 * m / n * 1.05 + 0.6))
    show(ax[0, 0], X, "(a) Original")
    show(ax[0, 1], B, f"(b) Out-of-focus blur ($s$={s:g}) + noise")
    show(ax[1, 0], X_naive, f"(c) Naive least squares, err = {e_text}")
    show(ax[1, 1], X_reg, f"(d) Tikhonov, $\\lambda$ = {lam:.1e}, err = {rel_error(X_reg, X):.2f}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "ext_gauss_" + name + ".png"), dpi=200)
    plt.close(fig)


os.makedirs(FIG, exist_ok=True)
out_of_focus("chart", CHART, 360)
out_of_focus("portrait2", PORTRAIT2, 240)
