# CV-066: Low-Light Image Enhancement with Histogram Methods

- **Student:** نور الدين علاء فرحان شلال (Noor Al-Din Alaa Farhan Shallal)
- **Study:** Evening Study (الدراسة المسائية)
- **Project Code:** `CV-066`
- **Course & Lecturer:** Computer Vision (COM404) — Dr. Almuntadher Mahmood, Department of Computer Engineering, Al-Farabi University
- **Repository:** `cv-066-low-light-enhancement`
- **Report:** [report/report.pdf](report/report.pdf) *(2 pages, A4, 11 pt)*

## Problem Summary

Underexposed real-world photographs compress pixel intensities into the bottom 10–15% of the dynamic range, hiding structural detail and degrading downstream inspection and recognition. This project benchmarks two classical, zero-training histogram methods from Lecture L3 (Image Formation)—Global Histogram Equalisation (HSV V-channel) and CLAHE (`clipLimit=2.0`, `tileGridSize=(8,8)` on HSV V-channel)—against a power-law Gamma Correction baseline (`γ = 0.4` on BGR) on paired real low/normal-light photographs using PSNR and SSIM.

## Dataset

- **Name:** LOL (Low-Light) Dataset — `eval15` evaluation split
- **Official Page:** <https://daooshee.github.io/BMVC2018website/>
- **Mirror Used by Downloader:** `https://huggingface.co/datasets/geekyrakshit/LoL-Dataset/resolve/main/lol_dataset.zip` (only `eval15/` is extracted via HTTP Range requests; the 485-pair `our485/` training split is skipped)
- **Size on Disk:** `10.63 MB` total (well under the 50 MB limit)
- **Contents:** 15 paired real indoor scenes (`eval15/low/*.png` and `eval15/high/*.png`), all `600 × 400` 3-channel `uint8` PNG images (`1.png`, `22.png`, `23.png`, `55.png`, `79.png`, `111.png`, `146.png`, `179.png`, `493.png`, `547.png`, `665.png`, `669.png`, `748.png`, `778.png`, `780.png`)
- **Brightness Profile:** Mean HSV V-channel intensity is `18.51 ± 7.55` (range `9.45–32.16`) for low-light inputs versus `134.05 ± 26.29` (range `89.84–166.97`) for normal-light references.

## Reproducing from a Fresh Clone

Random seeds are fixed at `42` (`random.seed(42)`, `np.random.seed(42)`). Run these exact commands from the repository root:

```bash
pip install -r requirements.txt
python data/download_data.py
python src/evaluate.py
```

Optional standalone validation check of the 15 image pairs:

```bash
python src/prepare_data.py
```

Generated outputs:
- `results/metrics_summary.csv` — per-image and aggregate (`MEAN`, `STD`, `MIN`, `MAX`) PSNR, SSIM, and mean V-channel values
- `results/visual_comparison.png` — 5-column visual grid highlighting representative and failure cases
- `results/histograms_comparison.png` — before/after V-channel intensity PDF and CDF plots

## Quantitative Results (`n = 15` LOL `eval15` pairs)

| Method | Mean PSNR (dB) ↑ | Δ PSNR vs. Input | Mean SSIM ↑ | Δ SSIM vs. Input | Mean V (0–255) | PSNR Min–Max (dB) | SSIM Min–Max |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Low-Light Input | `7.77 ± 2.53` | — | `0.191 ± 0.092` | — | `18.51 ± 7.55` | `4.52–12.38` | `0.077–0.430` |
| **Gamma Baseline** (`γ = 0.4`, BGR) | `14.59 ± 4.19` | `+6.81` | **`0.621 ± 0.112`** | **`+0.430`** | `82.23 ± 15.35` | `8.15–22.69` | `0.420–0.747` |
| **Global HE** (HSV V-channel) | **`15.56 ± 1.64`** | **`+7.79`** | `0.397 ± 0.090` | `+0.205` | **`130.59 ± 2.12`** | `12.92–18.81` | `0.265–0.618` |
| **CLAHE** (`clip=2.0`, `8×8`, V) | `9.53 ± 3.07` | `+1.76` | `0.373 ± 0.125` | `+0.181` | `39.31 ± 11.14` | `5.55–15.92` | `0.188–0.667` |

*(Full per-image metrics for all 15 scenes are stored in [`results/metrics_summary.csv`](results/metrics_summary.csv). Reference mean V is `134.05 ± 26.29`.)*

### Key Takeaways & Failure Cases

- **Global HE** achieved the highest mean PSNR (`15.56 dB`) because it matches the dataset's average brightness (`μV = 130.59` vs. `134.05`), but its uniform stretch creates sparse histogram gaps and amplifies flat-region sensor noise, lowering SSIM to `0.397`. On darker-reference `780.png` (`GT μV = 89.8`), it overshoots to `133.2` and drops SSIM below the raw input (`0.284` vs. `0.295`).
- **Gamma (`γ = 0.4`)** delivered the best perceptual quality (`SSIM = 0.621`, `PSNR = 14.59 dB`) thanks to its smooth, monotonic curve that preserves local gradients.
- **CLAHE (`clipLimit=2.0`, `8×8`)** avoided Global HE over-stretching on moderately dark `179.png` (`SSIM = 0.667` vs. `0.416` for Global HE), but under-brightened ultra-dark inputs (`μV = 39.31` overall). Its worst failures occur on **`55.png`** (`low μV = 10.8`, `PSNR = 5.55 dB`, `SSIM = 0.191`) and **`23.png`** (`low μV = 10.8`, `PSNR = 5.59 dB`, `SSIM = 0.188`).

## Visual Comparison

![LOL eval15 Visual Comparison](results/visual_comparison.png)

## V-Channel Histogram Analysis

![Before/After HSV V-Channel Histograms](results/histograms_comparison.png)

## Directory Structure

```text
cv-066-low-light-enhancement/
├── README.md
├── requirements.txt
├── data/
│   ├── download_data.py       # Downloads & verifies only eval15 (10.63 MB)
│   └── eval15/                # Created locally by download_data.py (low/, high/)
├── src/
│   ├── prepare_data.py        # Loads & validates the 15 low/high image pairs
│   ├── enhance.py             # Gamma (0.4), Global HE (V), CLAHE (2.0, 8×8, V)
│   └── evaluate.py            # Computes PSNR/SSIM, CSV, comparison grid, histograms
├── results/
│   ├── metrics_summary.csv
│   ├── visual_comparison.png
│   └── histograms_comparison.png
└── report/
    └── report.pdf             # Strictly 2 pages, A4, 11 pt font
```

## Dataset Citation

```bibtex
@inproceedings{wei2018deep,
  title     = {Deep Retinex Decomposition for Low-Light Enhancement},
  author    = {Wei, Chen and Wang, Wenjing and Yang, Wenhan and Liu, Jiaying},
  booktitle = {British Machine Vision Conference (BMVC)},
  year      = {2018}
}
```

## AI Assistance Disclosure

In accordance with Al-Farabi University COM404 academic integrity guidelines, AI coding assistance (Google Antigravity) was used to help draft boilerplate Python scripts (`data/download_data.py`, `src/prepare_data.py`, `src/enhance.py`, `src/evaluate.py`), formatting templates for `README.md`, and the PDF layout script for `report/report.pdf`. All dataset downloads, enhancement pipelines, quantitative PSNR/SSIM evaluations, visual figures, and failure analyses were executed locally on the real 15 LOL `eval15` image pairs and verified against the generated `results/metrics_summary.csv`.
