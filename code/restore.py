import io

import numpy as np
from PIL import Image, ImageOps

from deblur import motion_blur_matrix

BLUR_TYPES = {
    "motion_h": "Horizontal motion",
    "motion_v": "Vertical motion",
    "gaussian": "Gaussian (out of focus)",
}


# ---------------- Blur matrices ----------------
def gaussian_blur_matrix(n, sigma):
    """n x n matrix that convolves a vector with a normalised Gaussian (zero boundary)."""
    r = max(1, int(np.ceil(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    A = np.zeros((n, n))
    for t, off in enumerate(range(-r, r + 1)):
        A += k[t] * np.eye(n, k=off)
    return A


def blur_operators(kind, size, m, n):
    """Return (A_r, A_c) for an m x n image. size = L for motion blur, sigma for Gaussian."""
    if kind == "motion_h":
        return np.eye(m), motion_blur_matrix(n, int(size))
    if kind == "motion_v":
        return motion_blur_matrix(m, int(size)), np.eye(n)
    if kind == "gaussian":
        return gaussian_blur_matrix(m, float(size)), gaussian_blur_matrix(n, float(size))
    raise ValueError(f"unknown blur type: {kind}")


def pad_width(kind, size):
    """Border added around real photos so the zero boundary does not darken the edges (3x the blur reach)."""
    reach = int(size) if kind.startswith("motion") else int(np.ceil(3 * float(size)))
    return 3 * reach


# ---------------- Image input/output ----------------
def load_image(source, width=None, color=False):
    """Load any PIL-readable image as an (m, n, channels) array with values in [0, 1]."""
    img = Image.open(io.BytesIO(source) if isinstance(source, bytes) else source)
    img = ImageOps.exif_transpose(img)  # respect phone camera orientation
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", img.size, (255, 255, 255, 255)), img)
    img = img.convert("RGB" if color else "L")
    if width and img.width > width:
        img = img.resize((width, max(8, round(img.height * width / img.width))), Image.LANCZOS)
    X = np.asarray(img, dtype=float) / 255.0
    return X if X.ndim == 3 else X[:, :, None]


def to_uint8(X):
    X = np.clip(X, 0, 1)
    X = X[:, :, 0] if X.shape[2] == 1 else X
    return (X * 255).round().astype(np.uint8)


def save_image(X, path):
    Image.fromarray(to_uint8(X)).save(path)


# ---------------- Quality measures ----------------
def rel_error(X_hat, X):
    return float(np.linalg.norm(X_hat - X) / np.linalg.norm(X))


def psnr(X_hat, X):
    """Peak signal-to-noise ratio in dB (higher is better). None means identical images."""
    mse = np.mean((np.clip(X_hat, 0, 1) - X) ** 2)
    return None if mse == 0 else float(10 * np.log10(1.0 / mse))


def _gradients(X):
    X = np.clip(X, 0, 1)
    return np.concatenate([np.diff(X, axis=0).ravel(), np.diff(X, axis=1).ravel()])


def edge_similarity(X_hat, X):
    """Cosine similarity (in %) between the edges (gradients) of X_hat and X."""
    g_hat, g = _gradients(X_hat), _gradients(X)
    denom = np.linalg.norm(g_hat) * np.linalg.norm(g)
    return float(100 * g_hat @ g / denom) if denom > 0 else 0.0


def sharpness(X):
    """Mean absolute gradient. No-reference measure: rises with sharper edges, but also with noise."""
    return float(np.mean(np.abs(_gradients(X))))


# ---------------- Blind blur estimation (for real blurry photos) ----------------
def cepstrum_peak(G, axis, qmax=60):
    """
    Motion blur of length L puts periodic zeros in the spectrum of every row, which
    shows up as a sharp negative peak at L in the cepstrum (inverse FFT of log spectrum).
    Returns (L, strength) where strength is a robust z-score of that peak.
    """
    if axis == 0:
        G = G.T
    D = np.diff(G, axis=1)                                   # gradient whitens the spectrum
    n = D.shape[1]
    P = np.log(np.abs(np.fft.fft(D * np.hanning(n), axis=1)) ** 2 + 1e-12).mean(axis=0)
    C = np.real(np.fft.ifft(P))
    q = np.arange(3, max(4, min(qmax, n // 4)))
    local = np.array([C[i] - np.median(C[max(1, i - 4):i + 5]) for i in q])
    i = int(np.argmin(local))
    mad = np.median(np.abs(local - np.median(local))) * 1.4826 + 1e-12
    return int(q[i]), float(-local[i] / mad)


def reblur_sigma(G, s0=2.0):
    """
    Estimate Gaussian blur from edges: blurring again by s0 weakens an edge of blur sigma
    by R = sqrt(sigma^2 + s0^2) / sigma, so sigma = s0 / sqrt(R^2 - 1).
    """
    m, n = G.shape
    G2 = gaussian_blur_matrix(m, s0) @ G @ gaussian_blur_matrix(n, s0).T

    def grad_mag(Z):
        gx, gy = np.zeros_like(Z), np.zeros_like(Z)
        gx[:, 1:-1] = (Z[:, 2:] - Z[:, :-2]) / 2
        gy[1:-1] = (Z[2:] - Z[:-2]) / 2
        return np.hypot(gx, gy)

    b = 3 * int(np.ceil(3 * s0))
    g1, g2 = grad_mag(G)[b:-b, b:-b], grad_mag(G2)[b:-b, b:-b]
    edges = g1 > np.percentile(g1, 95)                       # strongest 5% of edges
    R = np.median(g1[edges] / (g2[edges] + 1e-12))
    return float(s0 / np.sqrt(max(R ** 2 - 1, 1e-6)))


def estimate_blur(X, kind="auto"):
    """Guess blur type and size from an already-blurred image."""
    G = X[:, :, 0] if X.shape[2] == 1 else X @ np.array([0.299, 0.587, 0.114])   # luminance
    Lh, zh = cepstrum_peak(G, axis=1)
    Lv, zv = cepstrum_peak(G, axis=0)
    sigma = reblur_sigma(G)
    evidence = {"h_len": Lh, "h_strength": zh, "v_len": Lv, "v_strength": zv, "sigma": sigma}

    if kind == "auto":
        if zh >= 12 and zh >= 2.0 * zv:
            kind = "motion_h"
        elif zv >= 12 and zv >= 2.0 * zh:
            kind = "motion_v"
        else:
            kind = "gaussian"
    size = {"motion_h": Lh, "motion_v": Lv, "gaussian": round(max(sigma, 0.5), 2)}[kind]
    return kind, size, evidence


LAMBDA_FLOOR = 1e-2   # noise gain s/(s^2+lam) <= 1/(2 sqrt(lam)) = 5x


def restore_blurry(B, kind, size, lam=None, lams=np.logspace(-7, 1, 161), strength=1.0):
    """
    Restore an already-blurred image with blur (kind, size). The border is padded with a
    mirror image of the photo so the zero-boundary model does not create dark frames or ripples.
    lam = None uses max(strength * GCV lambda, LAMBDA_FLOOR). On real photos the blur model
    is never exact (estimated size, JPEG artefacts), which acts like extra noise that GCV
    cannot see, so strength > 1 and a floor on lambda (limits noise amplification) help.
    """
    p = pad_width(kind, size)
    Bp = np.pad(B, ((p, p), (p, p), (0, 0)), mode="symmetric")
    op = SeparableTikhonov(*blur_operators(kind, size, *Bp.shape[:2]))
    Bhat = op.to_spectral(Bp)
    gcv = op.gcv_curve(Bhat, lams)
    gcv_lam = float(lams[np.argmin(gcv)])
    used = max(gcv_lam * strength, LAMBDA_FLOOR) if lam is None else float(lam)
    crop = lambda Z: Z[p:-p, p:-p]
    return {
        "restored": crop(op.solve(Bhat, used)),
        "naive": crop(op.solve(Bhat, 0)),
        "used_lam": used, "gcv_lam": gcv_lam, "gcv": gcv, "lams": lams, "op": op,
    }


# ---------------- Solver ----------------
class SeparableTikhonov:
    def __init__(self, Ar, Ac):
        self.Ar, self.Ac = Ar, Ac
        self.Ur, sr, Vrt = np.linalg.svd(Ar)
        self.Uc, sc, Vct = np.linalg.svd(Ac)
        self.Vr, self.Vc = Vrt.T, Vct.T
        self.S = np.outer(sr, sc)                       # singular values of the full operator
        self.sigma = np.sort(self.S.ravel())[::-1]

    @property
    def cond(self):
        return float(self.sigma[0] / self.sigma[-1]) if self.sigma[-1] > 0 else None

    def apply(self, X):
        """Blur every channel: A_r X A_c^T."""
        return np.stack([self.Ar @ X[:, :, c] @ self.Ac.T for c in range(X.shape[2])], axis=2)

    def to_spectral(self, B):
        """U_r^T B U_c for every channel (the data in the singular-vector basis)."""
        return np.stack([self.Ur.T @ B[:, :, c] @ self.Uc for c in range(B.shape[2])], axis=2)

    def filter(self, lam):
        if lam == 0:
            with np.errstate(divide="ignore"):
                F = np.where(self.S > 0, 1.0 / self.S, 0.0)
        else:
            F = self.S / (self.S ** 2 + lam)
        return F[:, :, None]

    def solve(self, Bhat, lam):
        """Tikhonov solution for one lambda (lam = 0 gives the naive least-squares solution)."""
        Y = self.filter(lam) * Bhat
        return np.stack([self.Vr @ Y[:, :, c] @ self.Vc.T for c in range(Y.shape[2])], axis=2)

    def error_curve(self, Bhat, X, lams):
        """Relative error for many lambdas, computed in the SVD basis (V_r, V_c are orthogonal)."""
        Xs = np.stack([self.Vr.T @ X[:, :, c] @ self.Vc for c in range(X.shape[2])], axis=2)
        nx = np.linalg.norm(X)
        return np.array([np.linalg.norm(self.filter(l) * Bhat - Xs) / nx for l in lams])

    def gcv_curve(self, Bhat, lams):
        """
        Generalised cross-validation score for many lambdas (normalised so that
        different image sizes can be compared). Needs only the blurred data.
        """
        S2 = self.S ** 2
        N = S2.size
        out = []
        for l in lams:
            f = S2 / (S2 + l)
            res = np.mean(((1 - f)[:, :, None] * Bhat) ** 2)
            out.append(res / (1 - f.sum() / N) ** 2)
        return np.array(out)
