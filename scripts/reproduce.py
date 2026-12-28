#!/usr/bin/env python3
"""
Reproducible image audit of Baroni et al., Cell Proliferation (2009),
doi:10.1111/j.1365-2184.2009.00609.x (PMC6495934).

The same 4-lane loading-control blot is shown five times:
  Fig. 8, labelled alpha-tubulin
  Fig. 5d, labelled beta-actin, same orientation as Fig. 8
  Fig. 4b, Fig. 4d and Fig. 9b, labelled beta-actin, horizontally flipped

Usage (from the repository root):
    python3 scripts/reproduce.py            # verify checksums and recompute every reported number
    python3 scripts/reproduce.py --figures  # also regenerate figures/fig1_blots_5way_evidence.png

Exit status is 0 only if every check passes.
Requires: opencv-python-headless, numpy, scipy.
Author: lordmaster (mithril-logic)
"""
import hashlib
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import uniform_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
FIGS = os.path.join(ROOT, "figures")

# SHA-256 of the unmodified PMC figure JPEGs.
EXPECTED_SHA256 = {
    "CPR-42-541-g006.jpg": "93402326d0bdbf1e44de2faa600f79334243f3bf80f85a58cbed6ffaba65b961",
    "CPR-42-541-g007.jpg": "f7d5b098c100959b71476cbf601e6ae0695cd7934a8439a9f86b55bd144baa9c",
    "CPR-42-541-g010.jpg": "3a641b18b2fe8d175397816c8e6a6a9947fc3b302914c29b00229e604e743fd6",
    "CPR-42-541-g011.jpg": "053de6f732dbc0573a4c6d5d5403799fb84693b674bd4440efa8aa44145eec27",
}

# Published figure panel -> (file, crop box x0, y0, x1, y1), grayscale.
STRIPS = {
    "Fig4b_beta-actin": ("CPR-42-541-g006.jpg", (79, 369, 195, 394)),
    "Fig4d_beta-actin": ("CPR-42-541-g006.jpg", (349, 368, 465, 394)),
    "Fig5d_beta-actin": ("CPR-42-541-g007.jpg", (482, 534, 616, 564)),
    "Fig8_alpha-tubulin": ("CPR-42-541-g010.jpg", (110, 108, 298, 152)),
    "Fig9b_beta-actin": ("CPR-42-541-g011.jpg", (456, 174, 598, 207)),
}

# Expected pairwise results, rounded to 4 decimals (MAD to 2).
# flip True means the best alignment is a horizontal flip of the second crop.
EXPECTED = {
    ("Fig8_alpha-tubulin", "Fig9b_beta-actin"): dict(flip=True, ncc=0.9807, ncc_unflipped=0.9430, hp_ncc=0.9470, ssim=0.9654, mad=3.97),
    ("Fig5d_beta-actin", "Fig8_alpha-tubulin"): dict(flip=False, ncc=0.9632, ncc_unflipped=0.9632, hp_ncc=0.9304, ssim=0.9501, mad=5.63),
    ("Fig5d_beta-actin", "Fig9b_beta-actin"): dict(flip=True, ncc=0.9672, ncc_unflipped=0.9305, hp_ncc=0.9387, ssim=0.9514, mad=5.06),
    ("Fig4b_beta-actin", "Fig4d_beta-actin"): dict(flip=False, ncc=0.9726, ncc_unflipped=0.9726, hp_ncc=0.9589, ssim=0.9634, mad=3.83),
    ("Fig4d_beta-actin", "Fig8_alpha-tubulin"): dict(flip=True, ncc=0.9502, ncc_unflipped=0.9157, hp_ncc=0.9252, ssim=0.9104, mad=8.67),
    ("Fig4b_beta-actin", "Fig8_alpha-tubulin"): dict(flip=True, ncc=0.9318, ncc_unflipped=0.9012, hp_ncc=0.8986, ssim=0.9028, mad=8.34),
    ("Fig4d_beta-actin", "Fig9b_beta-actin"): dict(flip=False, ncc=0.9452, ncc_unflipped=0.9452, hp_ncc=0.9192, ssim=0.9104, mad=7.35),
    ("Fig4b_beta-actin", "Fig5d_beta-actin"): dict(flip=True, ncc=0.9352, ncc_unflipped=0.9086, hp_ncc=0.9079, ssim=0.8865, mad=9.45),
}

FAILURES = []
N_CHECKS = 0


def check(label, condition, detail=""):
    global N_CHECKS
    N_CHECKS += 1
    status = "PASS" if condition else "FAIL"
    if not condition:
        FAILURES.append(label)
    print(f"  [{status}] {label}" + (f"  -> {detail}" if detail else ""))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ssim_gray(a, b):
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu1 = uniform_filter(a, size=7)
    mu2 = uniform_filter(b, size=7)
    s1_sq = np.maximum(0.0, uniform_filter(a * a, size=7) - mu1 * mu1)
    s2_sq = np.maximum(0.0, uniform_filter(b * b, size=7) - mu2 * mu2)
    s12 = uniform_filter(a * b, size=7) - mu1 * mu2
    num = (2 * mu1 * mu2 + c1) * (2 * s12 + c2)
    den = (mu1 * mu1 + mu2 * mu2 + c1) * (s1_sq + s2_sq + c2)
    return float(np.mean(num / den))


def ncc_val(a, b):
    sa, sb = a - a.mean(), b - b.mean()
    d = float(np.linalg.norm(sa) * np.linalg.norm(sb))
    return float(np.sum(sa * sb) / d) if d > 1e-6 else 0.0


def hp_ncc(a, b, sigma=3.0):
    ha = a - cv2.GaussianBlur(a, (0, 0), sigma)
    hb = b - cv2.GaussianBlur(b, (0, 0), sigma)
    return ncc_val(ha, hb)


def best_aligned_metrics(c1, c2, allow_hflip=True):
    """Resize c2 to c1, search small shifts, optionally try a horizontal flip."""
    h, w = c1.shape
    a = c1.astype(np.float32)
    best = None
    for flip in ([False, True] if allow_hflip else [False]):
        src = cv2.flip(c2, 1) if flip else c2
        b0 = cv2.resize(src, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        for dy in range(-3, 4):
            for dx in range(-4, 5):
                y1a, y2a = max(0, dy), min(h, h + dy)
                x1a, x2a = max(0, dx), min(w, w + dx)
                y1b, y2b = max(0, -dy), min(h, h - dy)
                x1b, x2b = max(0, -dx), min(w, w - dx)
                pa = a[y1a:y2a, x1a:x2a]
                pb = b0[y1b:y2b, x1b:x2b]
                if pa.size < 200:
                    continue
                n = ncc_val(pa, pb)
                if best is None or n > best["ncc"]:
                    best = {
                        "flip": flip,
                        "dx": dx,
                        "dy": dy,
                        "ncc": round(n, 4),
                        "hp_ncc": round(hp_ncc(pa, pb), 4),
                        "ssim": round(ssim_gray(pa, pb), 4),
                        "mad": round(float(np.mean(np.abs(pa - pb))), 2),
                        "overlap_wh": [int(pa.shape[1]), int(pa.shape[0])],
                    }
    return best


def load_crop(fname, bbox):
    im = cv2.imread(os.path.join(DATA, fname), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise SystemExit(f"could not read {fname}")
    x0, y0, x1, y1 = bbox
    return im[y0:y1, x0:x1]


def pair_metrics(crops, a, b):
    m = best_aligned_metrics(crops[a], crops[b], allow_hflip=True)
    m_noflip = best_aligned_metrics(crops[a], crops[b], allow_hflip=False)
    m["ncc_unflipped"] = m_noflip["ncc"]
    return m


def render_figure(crops):
    os.makedirs(FIGS, exist_ok=True)
    order = [
        ("Fig 8: alpha-tubulin (REF)", "Fig8_alpha-tubulin", False),
        ("Fig 5d: beta-actin", "Fig5d_beta-actin", False),
        ("Fig 9b: beta-actin", "Fig9b_beta-actin", True),
        ("Fig 4d: beta-actin", "Fig4d_beta-actin", True),
        ("Fig 4b: beta-actin", "Fig4b_beta-actin", True),
    ]
    w_t, h_t = 360, 72
    ref = cv2.resize(crops["Fig8_alpha-tubulin"], (w_t, h_t), interpolation=cv2.INTER_CUBIC)

    def make_row(label, img, flipped):
        im_r = cv2.resize(cv2.flip(img, 1) if flipped else img, (w_t, h_t), interpolation=cv2.INTER_CUBIC)
        lo, hi = np.percentile(im_r, [2, 98])
        im_ce = np.clip((im_r.astype(np.float32) - lo) / max(1.0, hi - lo) * 255, 0, 255).astype(np.uint8)
        lbl = np.full((h_t, 270, 3), 248, dtype=np.uint8)
        cv2.putText(lbl, label, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (15, 15, 15), 1, cv2.LINE_AA)
        sub = "(horizontally flipped to align)" if flipped else "(original orientation)"
        cv2.putText(lbl, sub, (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 20, 20) if flipped else (80, 80, 80), 1, cv2.LINE_AA)
        orig = cv2.cvtColor(im_r, cv2.COLOR_GRAY2BGR)
        ce = cv2.cvtColor(im_ce, cv2.COLOR_GRAY2BGR)
        ov = np.stack([im_r, im_r, ref], axis=-1)
        sep = np.full((h_t, 8, 3), 255, dtype=np.uint8)
        return np.hstack([lbl, sep, orig, sep, ce, sep, ov])

    width = 270 + 8 + w_t + 8 + w_t + 8 + w_t
    hdr = np.full((34, width, 3), 35, dtype=np.uint8)
    cv2.putText(hdr, "Published Figure & Label", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(hdr, "Aligned Strip (Original Grayscale)", (288, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(hdr, "Contrast-Stretched (2-98%)", (278 + w_t + 18, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(hdr, "Red/Cyan Overlay vs Fig 8 a-tubulin", (278 + 2 * w_t + 26, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    hsep = np.full((6, width, 3), 255, dtype=np.uint8)
    stacked = hdr
    for label, key, flipped in order:
        stacked = np.vstack([stacked, hsep, make_row(label, crops[key], flipped)])
    title = np.full((40, width, 3), 20, dtype=np.uint8)
    cv2.putText(
        title,
        "Baroni et al., Cell Prolif 2009 (PMC6495934) - same 4-lane blot as alpha-tubulin (Fig 8) and beta-actin (Figs 4b, 4d, 5d, 9b)",
        (10, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    out = os.path.join(FIGS, "fig1_blots_5way_evidence.png")
    cv2.imwrite(out, np.vstack([title, stacked]))
    return out


def main():
    want_figures = "--figures" in sys.argv[1:]
    print("Checksums")
    for fname, expected in EXPECTED_SHA256.items():
        path = os.path.join(DATA, fname)
        got = sha256(path) if os.path.exists(path) else "MISSING"
        check(f"SHA-256 {fname}", got == expected, got)

    crops = {name: load_crop(fname, bbox) for name, (fname, bbox) in STRIPS.items()}

    print("Pairwise blot comparisons")
    for (a, b), exp in EXPECTED.items():
        got = pair_metrics(crops, a, b)
        ok = (
            got["flip"] == exp["flip"]
            and got["ncc"] == exp["ncc"]
            and got["ncc_unflipped"] == exp["ncc_unflipped"]
            and got["hp_ncc"] == exp["hp_ncc"]
            and got["ssim"] == exp["ssim"]
            and got["mad"] == exp["mad"]
        )
        orient = "H-FLIP" if got["flip"] else "SAME"
        detail = (
            f"{orient} NCC={got['ncc']:.4f} unflipped={got['ncc_unflipped']:.4f} "
            f"HP-NCC={got['hp_ncc']:.4f} SSIM={got['ssim']:.4f} MAD={got['mad']:.2f}"
        )
        check(f"{a} vs {b}", ok, detail)

    # Orientation claim: the three flipped panels match Fig. 8 better after a horizontal flip.
    for other in ("Fig4b_beta-actin", "Fig4d_beta-actin"):
        got = pair_metrics(crops, other, "Fig8_alpha-tubulin")
        check(
            f"{other} matches Fig 8 better after horizontal flip",
            got["flip"] and got["ncc"] > got["ncc_unflipped"],
            f"flipped {got['ncc']:.4f} vs unflipped {got['ncc_unflipped']:.4f}",
        )
    got = pair_metrics(crops, "Fig8_alpha-tubulin", "Fig9b_beta-actin")
    check(
        "Fig 8 matches Fig 9b better after horizontal flip",
        got["flip"] and got["ncc"] > got["ncc_unflipped"],
        f"flipped {got['ncc']:.4f} vs unflipped {got['ncc_unflipped']:.4f}",
    )
    same = pair_metrics(crops, "Fig5d_beta-actin", "Fig8_alpha-tubulin")
    check("Fig 5d matches Fig 8 without a flip", (not same["flip"]) and same["ncc"] >= 0.96, f"NCC={same['ncc']:.4f}")

    if want_figures:
        out = render_figure(crops)
        check("evidence figure written", os.path.exists(out) and os.path.getsize(out) > 1000, out)

    print(f"{N_CHECKS - len(FAILURES)}/{N_CHECKS} checks passed")
    if FAILURES:
        print("Failed:")
        for f in FAILURES:
            print("  -", f)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
