import numpy as np
from PIL import Image, ImageOps


def gaussian_blur_matrix(n, s):
    r = max(1, int(np.ceil(3 * s)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    k = k / k.sum()
    A = np.zeros((n, n))
    for t in range(2 * r + 1):
        A += k[t] * np.eye(n, k=t - r)
    return A


def load_image(path, width):
    img = ImageOps.exif_transpose(Image.open(path))
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", img.size, (255, 255, 255, 255)), img)
    img = img.convert("L")
    if img.width > width:
        img = img.resize((width, max(8, round(img.height * width / img.width))), Image.LANCZOS)
    return np.asarray(img, dtype=float) / 255.0


def rel_error(X_hat, X):
    return np.linalg.norm(X_hat - X) / np.linalg.norm(X)


def psnr(X_hat, X):
    return 10 * np.log10(1.0 / np.mean((np.clip(X_hat, 0, 1) - X) ** 2))


class SeparableTikhonov:
    def __init__(self, Ar, Ac):
        self.Ar, self.Ac = Ar, Ac
        self.Ur, sr, Vrt = np.linalg.svd(Ar)
        self.Uc, sc, Vct = np.linalg.svd(Ac)
        self.Vr, self.Vc = Vrt.T, Vct.T
        self.S = np.outer(sr, sc)

    def cond(self):
        return self.S.max() / self.S.min()

    def apply(self, X):
        return self.Ar @ X @ self.Ac.T

    def to_spectral(self, B):
        return self.Ur.T @ B @ self.Uc

    def filter(self, lam):
        if lam == 0:
            return 1.0 / self.S
        return self.S / (self.S ** 2 + lam)

    def solve(self, Bhat, lam):
        return self.Vr @ (self.filter(lam) * Bhat) @ self.Vc.T

    def error_curve(self, Bhat, X, lams):
        Xs = self.Vr.T @ X @ self.Vc
        errs = []
        for lam in lams:
            errs.append(np.linalg.norm(self.filter(lam) * Bhat - Xs) / np.linalg.norm(X))
        return np.array(errs)
