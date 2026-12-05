import numpy as np
from PIL import Image

WIDTH = 240


def load_image(path):
    img = Image.open(path).convert("RGBA")
    white = Image.new("RGBA", img.size, (255, 255, 255, 255))
    img = Image.alpha_composite(white, img).convert("L")
    h = int(img.height * WIDTH / img.width)
    img = img.resize((WIDTH, h))
    return np.asarray(img, dtype=float) / 255.0


def motion_blur_matrix(n, L):
    A = np.zeros((n, n))
    half = L // 2
    for i in range(n):
        for j in range(max(0, i - half), min(n, i - half + L)):
            A[i, j] = 1.0 / L
    return A


def naive_least_squares(A, B):
    Xt = np.linalg.lstsq(A, B.T, rcond=None)[0]
    return Xt.T


def tikhonov_qr(A, B, lam):
    n = A.shape[1]
    M = np.vstack([A, np.sqrt(lam) * np.eye(n)])
    rhs = np.vstack([B.T, np.zeros((n, B.shape[0]))])
    Q, R = np.linalg.qr(M)
    Xt = np.linalg.solve(R, Q.T @ rhs)
    return Xt.T


def rel_error(X_hat, X):
    return np.linalg.norm(X_hat - X) / np.linalg.norm(X)
