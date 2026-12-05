# DeblurLab: Least-Squares Image Deblurring and Restoration

Recovering a sharp image from a blurred, noisy one is an ill-posed linear problem. This project shows why plain least squares fails on it and how Tikhonov regularisation fixes it. It comes with working Python code, a small local web app and a 34-page report.

Course project for **MAC F211, Linear Algebra and Its Applications** (BITS Pilani, K K Birla Goa Campus), taught by Dr. Vaibhav Mehandiratta. Written by Ayush Sanger.

## The idea

A blurred image is modelled as

```
b = A x + e
```

where `x` is the sharp image, `A` is the blur matrix, and `e` is noise. Solving `min ||Ax - b||` directly ("naive least squares") amplifies the noise, because `A` is badly conditioned. Tikhonov regularisation solves

```
min ||Ax - b||^2 + lambda ||x||^2
```

which keeps the noise under control. `deblur.py` solves it row by row through a QR factorisation. The 2-D solver in `restore.py` uses the SVD of the blur operators, so it applies the filter factors `s / (s^2 + lambda)` and never builds the full `A_c ⊗ A_r` matrix.

## Results

Horizontal motion blur, with a fixed random seed (Table 2.1 of the report). The text chart and the logo use blur length L = 15 and noise σ = 0.01; the two portraits use L = 11 and σ = 0.005.

| Image | Rel. error, blurred | Rel. error, naive LS | Rel. error, Tikhonov | PSNR, blurred → Tikhonov |
|---|---|---|---|---|
| Text chart | 0.2363 | 0.8496 | 0.1021 | 13.46 → 21.62 dB |
| BITS logo | 0.2245 | 0.8799 | 0.1202 | 15.71 → 21.39 dB |
| Portrait 1 | 0.0920 | 0.2595 | 0.0450 | 22.24 → 29.10 dB |
| Portrait 2 | 0.1177 | 0.2845 | 0.0552 | 20.96 → 28.22 dB |

- Tikhonov gains between 5.7 and 8.2 dB PSNR and roughly halves the relative error.
- Naive least squares is **worse than the blurred input** in every case.
- The best regularisation parameter is about 4.6×10⁻³ to 6.8×10⁻³.
- Condition numbers of the motion-blur matrices: about 5.7×10² (text chart) and 3.8×10² (logo). The matrix used for the portraits (n = 240, L = 11) is numerically singular, about 7.6×10¹⁶. A 2-D Gaussian (out-of-focus) blur gives values up to about 2.8×10¹⁰.

Extensions (raw output in [`test_images/ext_results.txt`](test_images/ext_results.txt), noise σ = 0.005):

- **Gaussian blur and colour images.** The separable solver handles both. On the text chart with out-of-focus blur (sigma = 2), naive least squares gives a relative error of about 3×10⁵ and Tikhonov gives 0.1031.
- **Blind restoration.** The blur type and size are estimated from the image itself (cepstrum for motion blur, a re-blur edge ratio for Gaussian blur), and the regularisation parameter is chosen by generalised cross-validation (GCV). It identified a vertical motion blur of size 9 and a Gaussian blur of sigma 1.69 (true value 1.5). It misclassified a horizontal motion blur of size 13 as Gaussian, and the result got worse (PSNR 22.57 → 21.56 dB). With the direction supplied, it recovered the size and reached 27.48 dB. The report keeps this failure case.

## Repository layout

| Path | Contents |
|---|---|
| [`code/deblur.py`](code/deblur.py) | Motion-blur matrix, naive least squares and Tikhonov via QR, for one image (a generated text placeholder unless you pass a photo). Writes four figures to `figures/`. |
| [`code/restore.py`](code/restore.py) | Gaussian and motion blur matrices, the separable Tikhonov solver (`SeparableTikhonov`), blur estimation, GCV, PSNR and relative error. |
| [`code/optimize.py`](code/optimize.py) | Command-line tool for choosing `lambda` and restoring an image. |
| [`code/app.py`](code/app.py), [`code/index.html`](code/index.html) | Local web app with "simulate" and "real" modes. |
| [`code/report_experiments.py`](code/report_experiments.py), [`code/report_extensions.py`](code/report_extensions.py) | Scripts behind the report's tables and figures (see the note on portraits below). |
| [`figures/`](figures) | Output from the scripts above. `figures/bits_logo/` holds an earlier `deblur.py` run on the BITS Pilani logo. |
| [`test_images/`](test_images) | Test chart, blurred inputs and the extension results. |
| [`report/`](report) | `main.tex`, the compiled `main.pdf`, its figures and the code listings it includes. |

## Running it

Python 3 with NumPy, Matplotlib and Pillow.

```bash
pip install numpy matplotlib pillow

# Naive vs Tikhonov on a generated text image; writes four figures to figures/
python code/deblur.py
python code/deblur.py test_images/test_chart.png     # or any image of your own

# Choose lambda on a simulated blur of a photo, or restore a photo that is already blurry
python code/optimize.py test_images/test_chart.png --scan
python code/optimize.py test_images/blur_motion13.png --real

# Local web app, then open http://127.0.0.1:8000
python code/app.py
```

`code/optimize.py` also takes `--blur`, `--size`, `--noise` and `--color`. Run `python code/optimize.py --help` for the details.

## Notes

- **The portrait experiments are left out.** The report's experiments use two portrait photographs. They are not included, and the report and the code listings call them "portrait 1" and "portrait 2". The portrait results appear in the report only as numbers. `report_experiments.py` and `report_extensions.py` expect `portrait_1.jpg` and `portrait_2.png` in the repository root. Supply your own photographs there to reproduce them; as shipped, those two scripts will not run.
- **The report PDF was rebuilt for this repository** without the portrait figures, so it is not the version I submitted. The source is in `report/main.tex`.
- **The photograph in `test_images/photo_*.jpg`**, and the outputs in `figures/` that are built from it, show a third-party test image, not one of the portraits above.
- **AI assistance.** The report has a Generative AI Usage Declaration. In short, I wrote the derivations, the first version of each program and the content myself. Claude (Anthropic) helped correct and test the code, draw the graphs and build the tables, and draft and reword some of the text. See the report for the full statement.
- **Licence.** No licence is attached, so all rights are reserved by default. Please ask before reusing the code or report.
