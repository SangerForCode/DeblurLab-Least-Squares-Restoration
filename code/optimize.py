"""
Check and optimise the restoration score.

Simulation (the photo is treated as the sharp ground truth):
    python optimize.py photo.jpg
    python optimize.py photo.jpg --blur gaussian --size 2 --noise 0.005
    python optimize.py photo.jpg --scan            # table over several blur sizes and noise levels

Real blurry photo (no ground truth; blur estimated from the image, lambda by GCV):
    python optimize.py blurry.jpg --real
    python optimize.py blurry.jpg --real --blur motion_h --sizes 5 9 15 21

Outputs (tables, images, plots) go to ../figures/
"""

import argparse
import csv
import os

import numpy as np
import matplotlib.pyplot as plt

from restore import (BLUR_TYPES, SeparableTikhonov, blur_operators, estimate_blur, load_image, psnr,
                     rel_error, restore_blurry, save_image)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
LAMBDAS = np.logspace(-7, 1, 161)
DEFAULT_SIZES = {"motion_h": [5, 9, 15, 21, 31], "motion_v": [5, 9, 15, 21, 31], "gaussian": [0.75, 1.5, 2.5, 4.0]}
DEFAULT_NOISES = [0.001, 0.005, 0.01, 0.02]


# ---------------- Simulation: find the best lambda and check GCV ----------------
def simulate(X, kind, size, noise, seed):
    m, n = X.shape[:2]
    op = SeparableTikhonov(*blur_operators(kind, size, m, n))
    B = op.apply(X) + noise * np.random.default_rng(seed).standard_normal(X.shape)
    Bhat = op.to_spectral(B)

    errs = op.error_curve(Bhat, X, LAMBDAS)          # needs the original (optimal lambda)
    gcv = op.gcv_curve(Bhat, LAMBDAS)                # does not need the original
    best_lam, gcv_lam = LAMBDAS[np.argmin(errs)], LAMBDAS[np.argmin(gcv)]
    X_best, X_gcv, X_naive = op.solve(Bhat, best_lam), op.solve(Bhat, gcv_lam), op.solve(Bhat, 0)

    return {
        "B": B, "X_best": X_best, "X_gcv": X_gcv, "X_naive": X_naive,
        "errs": errs, "gcv": gcv, "cond": op.cond,
        "best_lam": best_lam, "gcv_lam": gcv_lam,
        "psnr_blur": psnr(B, X), "psnr_naive": psnr(X_naive, X),
        "psnr_best": psnr(X_best, X), "psnr_gcv": psnr(X_gcv, X),
        "err_blur": rel_error(B, X), "err_naive": rel_error(X_naive, X),
        "err_best": rel_error(X_best, X), "err_gcv": rel_error(X_gcv, X),
    }


def single_run(X, args):
    r = simulate(X, args.blur, args.size, args.noise, args.seed)
    print(f"Blur: {BLUR_TYPES[args.blur]}, size {args.size}, noise {args.noise}, image {X.shape[0]}x{X.shape[1]}")
    print(f"Condition number of A: {r['cond']:.3e}\n")
    print(f"{'':32s}{'PSNR (dB)':>10s}{'rel. error':>12s}")
    rows = [("Blurred + noise", "blur"), ("Naive least squares (lambda=0)", "naive"),
            (f"Optimal lambda = {r['best_lam']:.2e}", "best"), (f"GCV lambda     = {r['gcv_lam']:.2e}", "gcv")]
    for name, k in rows:
        print(f"{name:32s}{r['psnr_' + k]:>10.2f}{r['err_' + k]:>12.4g}")
    print(f"\nPSNR gain (optimal vs blurred): {r['psnr_best'] - r['psnr_blur']:+.2f} dB")
    print(f"GCV is {r['psnr_best'] - r['psnr_gcv']:.2f} dB below the optimum (it never saw the original).")

    os.makedirs(OUT_DIR, exist_ok=True)
    save_image(r["X_best"], os.path.join(OUT_DIR, "opt_restored.png"))
    save_image(r["B"], os.path.join(OUT_DIR, "opt_blurred.png"))

    fig, ax1 = plt.subplots(figsize=(6.5, 3.8))
    ax1.loglog(LAMBDAS, r["errs"], label="relative error (needs original)")
    ax1.axvline(r["best_lam"], color="g", ls="--", label=f"optimal $\\lambda$={r['best_lam']:.1e}")
    ax1.axvline(r["gcv_lam"], color="r", ls=":", label=f"GCV $\\lambda$={r['gcv_lam']:.1e}")
    ax1.set_xlabel("$\\lambda$")
    ax1.set_ylabel("relative error")
    ax2 = ax1.twinx()
    ax2.loglog(LAMBDAS, r["gcv"], color="gray", alpha=0.6)
    ax2.set_ylabel("GCV score (gray)")
    ax1.legend(fontsize=8, loc="upper center")
    ax1.set_title("Choosing $\\lambda$: optimal vs GCV")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "opt_lambda_check.png"), dpi=200)
    print(f"\nSaved opt_restored.png, opt_blurred.png, opt_lambda_check.png in {os.path.abspath(OUT_DIR)}")


def scan(X, args):
    sizes = args.sizes or DEFAULT_SIZES[args.blur]
    header = ["size", "noise", "PSNR blurred", "optimal lambda", "PSNR optimal", "gain dB", "GCV lambda", "PSNR GCV"]
    rows = []
    print(f"Blur: {BLUR_TYPES[args.blur]}, image {X.shape[0]}x{X.shape[1]}\n")
    print("".join(f"{h:>15s}" for h in header))
    for size in sizes:
        for noise in DEFAULT_NOISES:
            r = simulate(X, args.blur, size, noise, args.seed)
            row = [size, noise, r["psnr_blur"], r["best_lam"], r["psnr_best"],
                   r["psnr_best"] - r["psnr_blur"], r["gcv_lam"], r["psnr_gcv"]]
            rows.append(row)
            print(f"{size:>15g}{noise:>15g}{row[2]:>15.2f}{row[3]:>15.2e}{row[4]:>15.2f}"
                  f"{row[5]:>+15.2f}{row[6]:>15.2e}{row[7]:>15.2f}")
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"scan_{args.blur}.csv")
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
    print(f"\nSaved {os.path.abspath(path)}")


# ---------------- Real blurry photo: estimate the blur, restore, compare neighbours ----------------
def real(B, args):
    kind, size, ev = estimate_blur(B, args.blur if args.blur_given else "auto")
    print(f"Image {B.shape[0]}x{B.shape[1]}\n")
    print("Blur detection evidence:")
    print(f"  horizontal motion: L = {ev['h_len']:<4d} signal strength {ev['h_strength']:.1f}")
    print(f"  vertical motion:   L = {ev['v_len']:<4d} signal strength {ev['v_strength']:.1f}")
    print(f"  Gaussian:          sigma = {ev['sigma']:.2f}")
    print(f"Estimated blur: {BLUR_TYPES[kind]}, size {size}\n")

    if args.sizes:
        sizes = args.sizes
    elif kind.startswith("motion"):
        sizes = sorted({max(3, int(round(size * f))) for f in (0.6, 0.8, 1.0, 1.25, 1.5)})
    else:
        sizes = sorted({round(max(0.5, size * f), 2) for f in (0.6, 0.8, 1.0, 1.25, 1.5)})

    results = []
    print(f"{'size':>8s}{'GCV lambda':>13s}")
    for s in sizes:
        r = restore_blurry(B, kind, s, lams=LAMBDAS, strength=args.strength)
        results.append((s, r["used_lam"], r["restored"]))
        print(f"{s:>8g}{r['used_lam']:>13.2e}{'   <- estimate' if s == size else ''}")

    os.makedirs(OUT_DIR, exist_ok=True)
    best = next((X for s, _, X in results if s == size), results[len(results) // 2][2])
    save_image(best, os.path.join(OUT_DIR, "real_restored.png"))
    show = [("Input (blurry)", B)] + [(f"{BLUR_TYPES[kind]}, size {s:g}, $\\lambda$={l:.1e}" + (" (estimate)" if s == size else ""), X)
                                      for s, l, X in results]
    fig, axes = plt.subplots(len(show), 1, figsize=(6, 2.6 * len(show)))
    for ax, (title, img) in zip(axes, show):
        img = np.clip(img, 0, 1)
        ax.imshow(img[:, :, 0] if img.shape[2] == 1 else img, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "real_candidates.png"), dpi=150)
    print(f"\nSaved real_restored.png and real_candidates.png (sizes around the estimate) in {os.path.abspath(OUT_DIR)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--blur", choices=list(BLUR_TYPES), default=None)
    ap.add_argument("--size", type=float, default=15, help="L for motion blur, sigma for Gaussian")
    ap.add_argument("--sizes", type=float, nargs="+", help="sizes to try in --scan / --real")
    ap.add_argument("--noise", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=742)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--color", action="store_true")
    ap.add_argument("--scan", action="store_true", help="table over blur sizes and noise levels")
    ap.add_argument("--real", action="store_true", help="the image is already blurry")
    ap.add_argument("--strength", type=float, default=4, help="--real: lambda = strength x GCV lambda")
    args = ap.parse_args()
    args.blur_given = args.blur is not None
    args.blur = args.blur or "motion_h"

    X = load_image(args.image, args.width, args.color)
    if args.real:
        real(X, args)
    elif args.scan:
        scan(X, args)
    else:
        single_run(X, args)


if __name__ == "__main__":
    main()
