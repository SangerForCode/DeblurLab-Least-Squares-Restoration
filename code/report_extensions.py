"""
Extension experiments for the report (Section 2.5), using the SVD-based solver in restore.py.

  E1  out-of-focus (Gaussian, two-dimensional) blur
  E2  colour images (each RGB channel restored separately)
  E3  blind restoration: the blur type and size are estimated from the blurred image itself

Run:  python report_extensions.py
Output: ../report/figures/ext_*.png and the numbers printed below.
"""

import io
import os

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from restore import (BLUR_TYPES, SeparableTikhonov, blur_operators, estimate_blur, load_image, psnr,
                     rel_error, restore_blurry, to_uint8)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
FIG = os.path.join(ROOT, "report", "figures")
os.makedirs(FIG, exist_ok=True)

CHART = os.path.join(ROOT, "test_images", "test_chart.png")
# supply your own portrait photographs (not included in this repository)
PORTRAIT1 = os.path.join(ROOT, "portrait_1.jpg")
PORTRAIT2 = os.path.join(ROOT, "portrait_2.png")
LAMBDAS = np.logspace(-6, 0, 61)
SEED = 742


def fmt_err(e):
    return f"{e:.2f}" if e < 100 else f"{e:.1e}"


def blur_label(kind, size):
    return {"motion_h": f"horizontal motion, L={size}", "motion_v": f"vertical motion, L={size}",
            "gaussian": f"out of focus, s={size}"}[kind]


def show(ax, X, title):
    X = np.clip(X, 0, 1)
    ax.imshow(X[:, :, 0] if X.shape[2] == 1 else X, cmap="gray", vmin=0, vmax=1)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def simulate(X, kind, size, noise):
    """Blur X with a known blur, add noise, restore with the best lambda."""
    m, n = X.shape[:2]
    op = SeparableTikhonov(*blur_operators(kind, size, m, n))
    B = op.apply(X) + noise * np.random.default_rng(SEED).standard_normal(X.shape)
    Bhat = op.to_spectral(B)
    errs = op.error_curve(Bhat, X, LAMBDAS)
    best = float(LAMBDAS[np.argmin(errs)])
    return op, B, op.solve(Bhat, 0), op.solve(Bhat, best), best


def report(name, X, B, X_naive, X_reg, lam, cond):
    print(f"{name:28s} cond={cond if cond is None else f'{cond:.2e}'}  best lambda={lam:.2e}")
    for label, Z in (("blurred", B), ("naive", X_naive), ("tikhonov", X_reg)):
        print(f"   {label:10s} rel.err={rel_error(Z, X):.4f}  PSNR={psnr(Z, X):.2f}")


# ---------------- E1: out-of-focus blur ----------------
def e1():
    print("\n=== E1: Gaussian (out-of-focus) blur, sigma = 2, noise = 0.005 ===")
    out = {}
    for name, path, width in (("chart", CHART, 360), ("portrait2", PORTRAIT2, 240)):
        X = load_image(path, width)
        op, B, X_naive, X_reg, lam = simulate(X, "gaussian", 2.0, 0.005)
        report(name, X, B, X_naive, X_reg, lam, op.cond)
        out[name] = (X, B, X_naive, X_reg, lam)
        if name == "chart":
            sr = np.linalg.svd(op.Ar, compute_uv=False)
            sc = np.linalg.svd(op.Ac, compute_uv=False)
            print(f"   A_r: {op.Ar.shape}, sigma {sr[0]:.3f}..{sr[-1]:.2e};  A_c: {op.Ac.shape}, sigma {sc[0]:.3f}..{sc[-1]:.2e}")

    for name, (X, B, X_naive, X_reg, lam) in out.items():
        m, n = X.shape[:2]
        fig, ax = plt.subplots(2, 2, figsize=(8, 8 * m / n * 1.05 + 0.6))
        show(ax[0, 0], X, "(a) Original")
        show(ax[0, 1], B, "(b) Out-of-focus blur ($s$=2) + noise")
        show(ax[1, 0], X_naive, f"(c) Naive least squares, err = {fmt_err(rel_error(X_naive, X))}")
        show(ax[1, 1], X_reg, f"(d) Tikhonov, $\\lambda$ = {lam:.1e}, err = {rel_error(X_reg, X):.2f}")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, f"ext_gauss_{name}.png"), dpi=200)
        plt.close(fig)


# ---------------- E2: colour ----------------
def e2():
    print("\n=== E2: colour images, horizontal motion blur L = 11, noise = 0.005 ===")
    panels = []
    for name, path in (("portrait1", PORTRAIT1), ("portrait2", PORTRAIT2)):
        X = load_image(path, 240, color=True)
        op, B, X_naive, X_reg, lam = simulate(X, "motion_h", 11, 0.005)
        report(name + " (colour)", X, B, X_naive, X_reg, lam, op.cond)
        panels.append((X, B, X_reg, lam))

    ratios = [X.shape[0] / X.shape[1] for X, *_ in panels]
    fig, ax = plt.subplots(2, 3, figsize=(9, 3 * sum(ratios) + 0.8), gridspec_kw={"height_ratios": ratios})
    for r, (X, B, X_reg, lam) in enumerate(panels):
        show(ax[r, 0], X, "Original")
        show(ax[r, 1], B, f"Blurred, PSNR = {psnr(B, X):.1f} dB")
        show(ax[r, 2], X_reg, f"Restored, PSNR = {psnr(X_reg, X):.1f} dB")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "ext_colour.png"), dpi=200)
    plt.close(fig)


# ---------------- E3: blind restoration ----------------
def hidden_blur(X, kind, size, noise=0.003, pad=40):
    """Blur a sharp image the way a camera would (scene continues past the border), save as JPEG."""
    Xp = np.pad(X, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    op = SeparableTikhonov(*blur_operators(kind, size, *Xp.shape[:2]))
    B = op.apply(Xp)[pad:-pad, pad:-pad]
    B = B + noise * np.random.default_rng(SEED).standard_normal(B.shape)
    buf = io.BytesIO()
    Image.fromarray(to_uint8(B)).save(buf, "JPEG", quality=90)
    return load_image(buf.getvalue(), None, color=X.shape[2] == 3)


def e3():
    print("\n=== E3: blind restoration (blur unknown to the algorithm) ===")
    cases = [("portrait2", PORTRAIT2, 240, True, "motion_h", 13),
             ("portrait1", PORTRAIT1, 240, True, "gaussian", 1.5),
             ("chart", CHART, 360, False, "motion_v", 9)]
    rows = []
    for name, path, width, colour, kind, size in cases:
        X = load_image(path, width, color=colour)
        B = hidden_blur(X, kind, size)
        est_kind, est_size, ev = estimate_blur(B)
        r = restore_blurry(B, est_kind, est_size, strength=4)
        print(f"{name:6s} true: {BLUR_TYPES[kind]}, {size}  ->  estimated: {BLUR_TYPES[est_kind]}, {est_size}")
        print(f"       evidence: h=({ev['h_len']}, {ev['h_strength']:.1f})  v=({ev['v_len']}, {ev['v_strength']:.1f})  sigma={ev['sigma']:.2f}")
        print(f"       lambda used={r['used_lam']:.2e} (GCV {r['gcv_lam']:.2e})  "
              f"PSNR {psnr(B, X):.2f} -> {psnr(r['restored'], X):.2f}  rel.err {rel_error(B, X):.4f} -> {rel_error(r['restored'], X):.4f}")
        rows.append((name, X, B, r["restored"], blur_label(kind, size), blur_label(est_kind, est_size)))
        if est_kind != kind:
            # Semi-blind: the user gives the blur direction, the size is still estimated
            _, est_size2, _ = estimate_blur(B, kind)
            r2 = restore_blurry(B, kind, est_size2, strength=4)
            print(f"       direction given -> estimated size {est_size2}, "
                  f"PSNR {psnr(B, X):.2f} -> {psnr(r2['restored'], X):.2f}  rel.err -> {rel_error(r2['restored'], X):.4f}")
            rows[-1] = (name, X, B, r2["restored"], blur_label(kind, size),
                        blur_label(kind, est_size2) + "\n(direction given by user)")

    fig, ax = plt.subplots(len(rows), 2, figsize=(7, 3.2 * len(rows) + 1.6),
                           gridspec_kw={"height_ratios": [X.shape[0] / X.shape[1] for _, X, *_ in rows]})
    for r, (name, X, B, R, true_label, est_label) in enumerate(rows):
        show(ax[r, 0], B, f"Blurry input\nhidden blur: {true_label}")
        show(ax[r, 1], R, f"Blind restoration\nestimated: {est_label}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "ext_blind.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    e1()
    e2()
    e3()
