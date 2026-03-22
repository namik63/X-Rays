
from pathlib import Path
import json
import math
import csv
import numpy as np
from PIL import Image

try:
    from skimage.metrics import structural_similarity as skimage_ssim
except Exception:
    skimage_ssim = None

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REF_DIR = DATA_DIR / "reference"
GEN_DIR = DATA_DIR / "generated"
UNC_DIR = DATA_DIR / "uncertainty"
MASK_DIR = DATA_DIR / "masks"
OUT_DIR = ROOT / "output"
OUT_DIR.mkdir(exist_ok=True)

REGIONS = ["lungs", "ribs", "clavicles", "heart_border", "retrocardiac"]

def load_gray(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("L"), dtype=np.float64)

def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))

def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))

def psnr(a: np.ndarray, b: np.ndarray, data_range: float = 255.0) -> float:
    m = mse(a, b)
    if m == 0:
        return float("inf")
    return float(20 * math.log10(data_range / math.sqrt(m)))

def fallback_ssim(a: np.ndarray, b: np.ndarray, data_range: float = 255.0) -> float:
    # Simple global SSIM fallback
    K1, K2 = 0.01, 0.03
    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2
    mu_x, mu_y = float(a.mean()), float(b.mean())
    sigma_x = float(a.var())
    sigma_y = float(b.var())
    sigma_xy = float(((a - mu_x) * (b - mu_y)).mean())
    num = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
    den = (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2)
    return float(num / den)

def ssim(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        a = a[mask]
        b = b[mask]
    if a.size == 0:
        return float("nan")
    if skimage_ssim is not None and mask is None:
        return float(skimage_ssim(a, b, data_range=255.0))
    return fallback_ssim(a, b, data_range=255.0)

def load_mask(name: str) -> np.ndarray:
    return np.array(Image.open(MASK_DIR / f"{name}.png").convert("L")) > 0

def expected_calibration_error(confidence: np.ndarray, correctness: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = confidence.size
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i < n_bins - 1:
            idx = (confidence >= lo) & (confidence < hi)
        else:
            idx = (confidence >= lo) & (confidence <= hi)
        if idx.sum() == 0:
            continue
        acc = correctness[idx].mean()
        conf = confidence[idx].mean()
        ece += (idx.sum() / total) * abs(acc - conf)
    return float(ece)

def summarize_case(case_name: str, masks: dict[str, np.ndarray]) -> dict:
    ref = load_gray(REF_DIR / f"{case_name}.png")
    gen = load_gray(GEN_DIR / f"{case_name}.png")
    unc = load_gray(UNC_DIR / f"{case_name}_uncertainty.png") / 255.0

    out = {
        "case": case_name,
        "mse": mse(ref, gen),
        "mae_l1": mae(ref, gen),
        "psnr_db": psnr(ref, gen),
        "ssim": ssim(ref, gen),
    }

    abs_err = np.abs(ref - gen)
    confidence = 1.0 - unc
    correctness = (abs_err <= 6.0).astype(np.float64)
    out["ece"] = expected_calibration_error(confidence.flatten(), correctness.flatten())

    for region_name, region_mask in masks.items():
        out[f"{region_name}_ssim"] = ssim(ref, gen, region_mask)
        out[f"{region_name}_mae"] = float(np.mean(np.abs(ref[region_mask] - gen[region_mask])))
    return out

def write_csv(rows: list[dict], path: Path):
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.array(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=0))

def main():
    masks = {name: load_mask(name) for name in REGIONS}
    case_names = sorted(p.stem for p in REF_DIR.glob("*.png"))
    rows = [summarize_case(case_name, masks) for case_name in case_names]
    write_csv(rows, OUT_DIR / "case_metrics.csv")

    aggregate = {"n_cases": len(rows)}
    metric_keys = [k for k in rows[0].keys() if k != "case"]
    for key in metric_keys:
        mean_val, std_val = mean_std([row[key] for row in rows])
        aggregate[f"{key}_mean"] = mean_val
        aggregate[f"{key}_std"] = std_val

    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(aggregate, f, indent=2)

    lines = []
    lines.append("AI-Supported Dual-Energy Chest Radiography Metrics Summary")
    lines.append("=" * 58)
    lines.append(f"Cases analyzed: {aggregate['n_cases']}")
    lines.append("")
    lines.append("Global image-fidelity metrics")
    lines.append(f"- MSE:   {aggregate['mse_mean']:.3f} ± {aggregate['mse_std']:.3f}")
    lines.append(f"- MAE/L1:{aggregate['mae_l1_mean']:.3f} ± {aggregate['mae_l1_std']:.3f}")
    lines.append(f"- PSNR:  {aggregate['psnr_db_mean']:.3f} ± {aggregate['psnr_db_std']:.3f} dB")
    lines.append(f"- SSIM:  {aggregate['ssim_mean']:.4f} ± {aggregate['ssim_std']:.4f}")
    lines.append("")
    lines.append("Region-wise SSIM")
    for region in REGIONS:
        lines.append(
            f"- {region.replace('_', ' ').title()}: "
            f"{aggregate[f'{region}_ssim_mean']:.4f} ± {aggregate[f'{region}_ssim_std']:.4f}"
        )
    lines.append("")
    lines.append("Uncertainty / calibration")
    lines.append(f"- Expected Calibration Error (ECE): {aggregate['ece_mean']:.4f} ± {aggregate['ece_std']:.4f}")
    lines.append("")
    best_case = max(rows, key=lambda r: r["ssim"])
    lines.append(f"Highest overall SSIM case: {best_case['case']} ({best_case['ssim']:.4f})")
    worst_region = min(
        REGIONS,
        key=lambda r: aggregate[f"{r}_ssim_mean"]
    )
    lines.append(f"Most challenging region by SSIM: {worst_region.replace('_', ' ').title()}")

    with open(OUT_DIR / "summary.txt", "w") as f:
        f.write("\n".join(lines))

    print("\n".join(lines))
    print("\nFiles written to:", OUT_DIR)

if __name__ == "__main__":
    main()
