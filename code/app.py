"""
Local web UI for least-squares deblurring.

Run:   python app.py
Open:  http://127.0.0.1:8000

Modes
  real      - unblur any blurry photo. Blur type/size are estimated automatically
              (cepstrum for motion blur, re-blur edge ratio for Gaussian blur),
              lambda is chosen by generalised cross-validation (GCV).
  simulate  - treat the photo as sharp ground truth, blur it, restore it, and score it.
"""

import base64
import io
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

from restore import (BLUR_TYPES, SeparableTikhonov, blur_operators, edge_similarity, estimate_blur,
                     load_image, psnr, rel_error, restore_blurry, sharpness, to_uint8)

HOST, PORT = "127.0.0.1", 8000
LAMBDAS = np.logspace(-7, 1, 161)


# ---------------- Helpers ----------------
def encode_image(X):
    buf = io.BytesIO()
    Image.fromarray(to_uint8(X)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def clean(obj):
    """Make the response valid JSON for the browser (no NaN/Infinity, no numpy types)."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def subsample(values, k=300):
    idx = np.unique(np.linspace(0, len(values) - 1, min(k, len(values))).astype(int))
    return [[int(i), float(values[i])] for i in idx]


def sweep_points(lams, vals, step=2):
    return [[float(l), float(v)] for l, v in zip(lams[::step], vals[::step])]


def score(X_hat, X):
    return {"rel_error": rel_error(X_hat, X), "psnr": psnr(X_hat, X), "edge_sim": edge_similarity(X_hat, X)}


# ---------------- Real blurry photo ----------------
def run_real(B, p):
    kind, size, evidence = estimate_blur(B, p["blur"])
    estimated = bool(p.get("auto_size")) or p["blur"] == "auto"
    if not p.get("auto_size"):
        size = float(p["size"])
    if kind.startswith("motion"):
        size = max(3, int(round(size)))

    r = restore_blurry(B, kind, size, p.get("lam"), LAMBDAS, float(p.get("strength", 4)))
    sh_in, sh_out = sharpness(B), sharpness(r["restored"])
    return {
        "mode": "real",
        "size": list(B.shape[:2]),
        "blur": {"kind": kind, "label": BLUR_TYPES[kind], "size": size, "estimated": estimated},
        "evidence": evidence,
        "cond": r["op"].cond,
        "gcv_lam": r["gcv_lam"],
        "used_lam": r["used_lam"],
        "images": {"input": encode_image(B), "naive": encode_image(r["naive"]),
                   "restored": encode_image(r["restored"])},
        "sharpness": {"input": sh_in, "restored": sh_out, "gain_pct": 100 * (sh_out / sh_in - 1) if sh_in else None},
        "gcv_curve": sweep_points(LAMBDAS, r["gcv"]),
        "singular_values": subsample(r["op"].sigma),
    }


# ---------------- Simulation (photo = ground truth) ----------------
def run_simulate(X, p):
    kind = "gaussian" if p["blur"] == "auto" else p["blur"]
    size = float(p["size"])
    m, n = X.shape[:2]
    op = SeparableTikhonov(*blur_operators(kind, size, m, n))
    rng = np.random.default_rng(int(p.get("seed", 742)))
    B = op.apply(X) + float(p["noise_std"]) * rng.standard_normal(X.shape)
    Bhat = op.to_spectral(B)

    errs = op.error_curve(Bhat, X, LAMBDAS)
    gcv = op.gcv_curve(Bhat, LAMBDAS)
    best_lam = float(LAMBDAS[np.argmin(errs)])
    gcv_lam = float(LAMBDAS[np.argmin(gcv)])
    used_lam = best_lam if p.get("lam") is None else float(p["lam"])

    X_reg, X_naive, X_gcv = op.solve(Bhat, used_lam), op.solve(Bhat, 0), op.solve(Bhat, gcv_lam)
    st = {"original": score(X, X), "blurred": score(B, X), "naive": score(X_naive, X),
          "restored": score(X_reg, X), "gcv": score(X_gcv, X)}
    return {
        "mode": "simulate",
        "size": [m, n],
        "blur": {"kind": kind, "label": BLUR_TYPES[kind], "size": size},
        "cond": op.cond,
        "best_lam": best_lam,
        "gcv_lam": gcv_lam,
        "used_lam": used_lam,
        "images": {"original": encode_image(X), "blurred": encode_image(B),
                   "naive": encode_image(X_naive), "restored": encode_image(X_reg)},
        "stats": st,
        "improvement": {
            "psnr_gain_db": st["restored"]["psnr"] - st["blurred"]["psnr"],
            "error_reduction_pct": 100 * (1 - st["restored"]["rel_error"] / st["blurred"]["rel_error"]),
            "edge_sim_gain": st["restored"]["edge_sim"] - st["blurred"]["edge_sim"],
        },
        "error_curve": sweep_points(LAMBDAS, errs),
        "singular_values": subsample(op.sigma),
    }


def run(p):
    raw = base64.b64decode(p["image"].split(",", 1)[1])
    X = load_image(raw, int(p["width"]), bool(p.get("color")))
    return run_simulate(X, p) if p.get("mode") == "simulate" else run_real(X, p)


# ---------------- HTTP server ----------------
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/", "/index.html"):
            self.send_error(404)
            return
        with open(__file__.replace("app.py", "index.html"), "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/api/deblur":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            result = clean(run(json.loads(self.rfile.read(length))))
            body, code = json.dumps(result).encode(), 200
        except Exception as e:
            body, code = json.dumps({"error": f"{type(e).__name__}: {e}"}).encode(), 400
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        print("[server]", fmt % args)


if __name__ == "__main__":
    print(f"Deblurring demo running at http://{HOST}:{PORT}")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
