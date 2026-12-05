import os

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

import deblur
from deblur import load_image, motion_blur_matrix, naive_least_squares, tikhonov_qr, rel_error

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIG = os.path.join(ROOT, "report", "figures")
CHART = os.path.join(ROOT, "test_images", "test_chart.png")
TESTS = [
    ("chart", CHART, 360, 15, 0.01),
    ("logo", os.path.join(ROOT, "BITS_Pilani-Logo.svg.webp"), 240, 15, 0.01),
    # supply your own portrait photographs (not included in this repository)
    ("portrait1", os.path.join(ROOT, "portrait_1.jpg"), 240, 11, 0.005),
    ("portrait2", os.path.join(ROOT, "portrait_2.png"), 240, 11, 0.005),
]
LABELS = {"chart": "text chart", "logo": "BITS logo", "portrait1": "portrait 1", "portrait2": "portrait 2"}
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1]
SEED = 742


def font(name, size):
    return ImageFont.truetype("C:/Windows/Fonts/" + name, size)


def make_test_chart(path):
    img = Image.new("L", (720, 480), 255)
    d = ImageDraw.Draw(img)
    d.text((24, 16), "Linear Algebra", font=font("georgiab.ttf", 64), fill=0)
    d.text((28, 100), "LAA  MAC F211", font=font("arialbd.ttf", 44), fill=40)
    d.text((28, 160), "Linear Algebra and Its Applications", font=font("ariali.ttf", 30), fill=0)
    d.text((28, 205), "BITS PILANI ITS MAGIC", font=font("courbd.ttf", 24), fill=0)
    d.text((28, 245), "Shape 1   Shape 2   Shape 3   Shape 4", font=font("comic.ttf", 24), fill=60)
    y, s = 300, 140
    d.rectangle((40, y, 40 + s, y + s), fill=30)
    d.ellipse((215, y, 215 + s, y + s), outline=0, width=10)
    d.polygon([(390 + s / 2, y), (390, y + s), (390 + s, y + s)], fill=90)
    for k in range(7):
        d.rectangle((565 + 20 * k, y, 565 + 20 * k + 9, y + s), fill=0)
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

    print("\n" + name, m, "x", n, "L =", L, "noise =", noise)
    print(f"sigma_min = {s[-1]:.4e}, cond = {s[0] / s[-1]:.4e}")
    print(f"blurred: err {rel_error(B, X):.4f}, PSNR {psnr(B, X):.2f}")
    print(f"naive:   err {rel_error(X_naive, X):.4f}, PSNR {psnr(X_naive, X):.2f}")

    results = {}
    for lam in LAMBDAS:
        results[lam] = tikhonov_qr(A, B, lam)
        print(f"lambda = {lam:g}: err {rel_error(results[lam], X):.4f}, PSNR {psnr(results[lam], X):.2f}")

    grid = np.logspace(-6, 0, 37)
    errs = np.array([rel_error(tikhonov_qr(A, B, lam), X) for lam in grid])
    best = grid[np.argmin(errs)]
    X_best = tikhonov_qr(A, B, best)
    print(f"best lambda = {best:.2e}: err {rel_error(X_best, X):.4f}, PSNR {psnr(X_best, X):.2f}")

    fig, ax = plt.subplots(2, 2, figsize=(8, 8 * m / n * 1.05 + 0.6))
    show(ax[0, 0], X, "(a) Original")
    show(ax[0, 1], B, f"(b) Blurred ($L$={L}) + noise ($\\sigma$={noise})")
    show(ax[1, 0], X_naive, f"(c) Naive least squares, err = {rel_error(X_naive, X):.2f}")
    show(ax[1, 1], X_best, f"(d) Tikhonov, $\\lambda$ = {best:.1e}, err = {rel_error(X_best, X):.2f}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name + "_comparison.png"), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(1, len(LAMBDAS), figsize=(3 * len(LAMBDAS), 3.2 * m / n + 0.4))
    for i, lam in enumerate(LAMBDAS):
        show(ax[i], results[lam], f"$\\lambda$ = {lam:g}, err = {rel_error(results[lam], X):.3f}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name + "_lambda_effect.png"), dpi=200)
    plt.close(fig)
    return s, grid, errs, best


def scan(path, width):
    deblur.WIDTH = width
    X = load_image(path)
    m, n = X.shape
    grid = np.logspace(-6, 0, 25)
    print("\nscan: L, noise, PSNR blurred, best lambda, PSNR restored, gain")
    for L in (9, 15, 21):
        A = motion_blur_matrix(n, L)
        for noise in (0.001, 0.005, 0.01, 0.02):
            B = X @ A.T + noise * np.random.default_rng(SEED).standard_normal((m, n))
            ps = [psnr(tikhonov_qr(A, B, lam), X) for lam in grid]
            i = int(np.argmax(ps))
            p0 = psnr(B, X)
            print(f"{L}, {noise}, {p0:.2f}, {grid[i]:.1e}, {ps[i]:.2f}, {ps[i] - p0:+.2f}")


def example3():
    A = np.array([[1, 1], [1, 1.001]])
    print("\nExample 1.3: cond(A) =", np.linalg.cond(A))
    for b in (np.array([2, 2.001]), np.array([2, 2.002])):
        x = np.linalg.solve(A, b)
        xr = np.linalg.solve(A.T @ A + 0.01 * np.eye(2), A.T @ b)
        print("b =", b, "exact x =", x, "Tikhonov x =", xr)


def main():
    os.makedirs(FIG, exist_ok=True)
    make_test_chart(CHART)
    fig1, ax1 = plt.subplots(figsize=(6.5, 3.6))
    fig2, ax2 = plt.subplots(figsize=(6.5, 3.6))
    for name, path, width, L, noise in TESTS:
        s, grid, errs, best = experiment(name, path, width, L, noise)
        ax1.semilogy(s, ".", markersize=3, label=f"{LABELS[name]} ($n$={len(s)}, $L$={L})")
        ax2.loglog(grid, errs, "o-", markersize=3, label=LABELS[name])
        ax2.axvline(best, ls=":", color=ax2.lines[-1].get_color())

    ax1.set_xlabel("index $i$")
    ax1.set_ylabel("singular value $\\sigma_i$")
    ax1.set_title("Singular values of the motion-blur matrices $A$")
    ax2.set_xlabel("$\\lambda$")
    ax2.set_ylabel("relative error")
    ax2.set_title("Reconstruction error vs regularization parameter")
    for fig, ax, file in ((fig1, ax1, "singular_values.png"), (fig2, ax2, "error_vs_lambda.png")):
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, file), dpi=200)

    scan(TESTS[1][1], 240)
    example3()


main()
