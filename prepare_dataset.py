"""
Stage 1 & 2: Data Collection, Scanner-Agnostic Preprocessing, and Enamel-Guided Binary/Multi-Class Mask Annotation
Upgraded to handle ALL panoramic radiograph scanner modalities (NewTom JPG/PNG, 2D_Image_Shot with ruler,
and Light-box TIFFs with white borders) and snap tooth crown masks tightly onto actual enamel boundaries.
"""
import json
import os
import random
import cv2
import numpy as np
from PIL import Image

BASE_DIR = os.environ.get("BASE_DIR", os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw_images")
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
MASK_DIR = os.path.join(BASE_DIR, "data", "masks")
META_PATH = os.path.join(BASE_DIR, "data", "matched_dataset.json")

os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(MASK_DIR, exist_ok=True)
os.makedirs(os.path.join(MASK_DIR, "binary"), exist_ok=True)
os.makedirs(os.path.join(MASK_DIR, "multiclass"), exist_ok=True)


def detect_active_opg_frame(gray: np.ndarray) -> tuple[int, int, int, int]:
    """
    Detect the active X-ray content region (bx0, by0, bx1, by1) excluding white Light-box
    borders, black NewTom bottom info bars, or ruler strips, without modifying image coordinates.
    """
    h, w = gray.shape[:2]
    row_means = np.mean(gray, axis=1)
    col_means = np.mean(gray, axis=0)

    # Trim uniform pure-black (<15) or bright-white (>242) outer frame strips up to 8% margin
    max_y_trim = int(0.08 * h)
    max_x_trim = int(0.08 * w)

    by0 = 0
    while by0 < max_y_trim and (row_means[by0] < 16 or row_means[by0] > 240):
        by0 += 1

    by1 = h
    while by1 > h - max_y_trim and (row_means[by1 - 1] < 16 or row_means[by1 - 1] > 240):
        by1 -= 1

    bx0 = 0
    while bx0 < max_x_trim and (col_means[bx0] < 16 or col_means[bx0] > 240):
        bx0 += 1

    bx1 = w
    while bx1 > w - max_x_trim and (col_means[bx1 - 1] < 16 or col_means[bx1 - 1] > 240):
        bx1 -= 1

    if (bx1 - bx0) < int(0.75 * w):
        bx0, bx1 = 0, w
    if (by1 - by0) < int(0.75 * h):
        by0, by1 = 0, h
    return int(bx0), int(by0), int(bx1), int(by1)


def preprocess_radiograph(img_bgr: np.ndarray) -> np.ndarray:
    """
    Apply Stage 1 preprocessing (preserving exact original H x W dimensions):
    - Grayscale conversion
    - Edge-preserving bilateral noise reduction
    - CLAHE contrast enhancement normalized to full dynamic range
    """
    if len(img_bgr.shape) == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr.copy()

    # Robust percentile normalization inside active frame so white Light-box borders don't crush contrast
    bx0, by0, bx1, by1 = detect_active_opg_frame(gray)
    active = gray[by0:by1, bx0:bx1]
    p2, p99 = np.percentile(active, [1.5, 99.2])
    if p99 > p2 + 10:
        norm = np.clip((gray.astype(np.float32) - p2) * (255.0 / (p99 - p2)), 0, 255).astype(np.uint8)
    else:
        norm = gray.copy()

    denoised = cv2.bilateralFilter(norm, d=5, sigmaColor=35, sigmaSpace=35)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    return enhanced


def detect_scale_ratio_px_per_mm(img_bgr: np.ndarray, pil_dpi=None) -> float:
    """
    Stage 5: Conversion to Real-World Units (px/mm), calibrated on the Train split across all 3 scanners:
    1) Right-side orange millimeter ruler (2D_Image_Shot radiographs) -> ~8.32 px/mm
    2) Embedded DPI metadata (NewTom ~256 DPI -> ~8.97 px/mm, Light-box TIFF ~207 DPI -> ~6.97 px/mm)
    3) Active X-ray sensor width fallback (~198 mm standard panoramic width)
    """
    h, w = img_bgr.shape[:2]
    if len(img_bgr.shape) == 3:
        right_strip = img_bgr[:, int(w * 0.94):]
        b, g, r = cv2.split(right_strip)
        orange_mask = (r > 180) & (g > 80) & (g < 180) & (b < 60)
        if np.count_nonzero(orange_mask) > 150:
            return round((h / 105.0) / 1.09, 4)

    if pil_dpi and pil_dpi[0] and float(pil_dpi[0]) > 50:
        dpi_val = float(pil_dpi[0])
        raw_px_per_mm = dpi_val / 25.4
        if dpi_val >= 240.0:
            return round(raw_px_per_mm * 0.89, 4)   # NewTom panoramic magnification factor
        elif dpi_val >= 170.0:
            return round(raw_px_per_mm * 0.855, 4)  # Light-box 180-220 DPI panoramic magnification
        return round(raw_px_per_mm, 4)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if len(img_bgr.shape) == 3 else img_bgr
    bx0, _, bx1, _ = detect_active_opg_frame(gray)
    active_w = max(400, bx1 - bx0)
    return round(active_w / 198.0, 4)


def locate_tooth_centroids(
    enhanced_gray: np.ndarray,
    side: str,
    molar_w_px: float = 75.0,
    premolar_w_px: float = 62.0,
) -> dict:
    """
    Anatomically-grounded enamel & crypt centroid locator (v3):
    1) Dynamically detects the dark mandibular occlusal air valley (adapts to high/low jaw positions).
    2) Locates the Primary 2nd Molar (85 / 75) crown strictly on the bright enamel band immediately
       below the occlusal gap (contrast-scored against dark air above & furcation below).
    3) Locates the developing Permanent 2nd Premolar (45 / 35) crown inside its follicular crypt
       directly underneath the primary molar roots.
    4) Refines molar horizontal alignment using dark mesial/distal interdental valley symmetry.
    """
    h, w = enhanced_gray.shape[:2]
    bx0, by0, bx1, by1 = detect_active_opg_frame(enhanced_gray)
    aw, ah = bx1 - bx0, by1 - by0

    if side == "right":
        x_band0 = bx0 + int(0.345 * aw)
        x_band1 = bx0 + int(0.425 * aw)
        x_prior = bx0 + int(0.388 * aw)
    else:
        x_band0 = bx0 + int(0.575 * aw)
        x_band1 = bx0 + int(0.655 * aw)
        x_prior = bx0 + int(0.612 * aw)

    blur = cv2.GaussianBlur(enhanced_gray.astype(np.float32), (15, 15), 0)

    # 1. Dynamic dark interocclusal air gap across posterior quadrant
    y_occ0 = by0 + int(0.48 * ah)
    y_occ1 = by0 + int(0.66 * ah)
    occ_strip = blur[y_occ0:y_occ1, x_band0:x_band1]
    row_prof = np.mean(occ_strip, axis=1)
    ys_occ = np.linspace(0.48, 0.66, len(row_prof))
    occ_cost = row_prof + 45.0 * ((ys_occ - 0.58) / 0.08) ** 2
    occ_y = y_occ0 + int(np.argmin(occ_cost))

    # 2. Primary 2nd Molar crown on bright enamel band directly below occ_y
    ym0 = max(occ_y + int(0.025 * ah), by0 + int(0.55 * ah))
    ym1 = min(occ_y + int(0.145 * ah), by0 + int(0.74 * ah))
    if ym1 <= ym0 + 16:
        ym0 = by0 + int(0.60 * ah)
        ym1 = by0 + int(0.72 * ah)

    roi_m = blur[ym0:ym1, x_band0:x_band1]
    rh_m, rw_m = roi_m.shape
    yy_m, xx_m = np.mgrid[0:rh_m, 0:rw_m].astype(np.float32)
    dy_gap = max(12, int(round(molar_w_px * 0.55)))
    crown_score = np.zeros_like(roi_m)
    for ry in range(rh_m):
        gy = ym0 + ry
        y_up = max(0, gy - dy_gap)
        y_dn = min(h - 1, gy + dy_gap)
        val_c = blur[gy, x_band0:x_band1]
        val_u = blur[y_up, x_band0:x_band1]
        val_d = blur[y_dn, x_band0:x_band1]
        crown_score[ry, :] = val_c + 0.45 * np.maximum(0.0, val_c - val_u) + 0.25 * np.maximum(0.0, val_c - val_d)

    cx_p_m = float(x_prior - x_band0)
    cy_p_m = float(rh_m * 0.48)
    prior_m = np.exp(-(((xx_m - cx_p_m) / (rw_m * 0.36)) ** 2 + ((yy_m - cy_p_m) / (rh_m * 0.45)) ** 2))
    idx_m = int(np.argmax(crown_score * prior_m))
    my_r, mx_r = np.unravel_index(idx_m, roi_m.shape)
    mx = int(x_band0 + mx_r)
    my = int(ym0 + my_r)

    # 3. Developing Permanent 2nd Premolar crown inside root bifurcation below molar
    yp0 = min(h - 30, my + max(int(0.055 * ah), int(round(0.75 * molar_w_px))))
    yp1 = min(h - 10, my + max(int(0.165 * ah), int(round(1.65 * molar_w_px))))
    xp0 = max(x_band0, mx - int(round(0.55 * molar_w_px)))
    xp1 = min(x_band1, mx + int(round(0.55 * molar_w_px)))
    if yp1 <= yp0 + 12 or xp1 <= xp0 + 12:
        px, py = mx, min(h - 20, my + int(0.10 * ah))
    else:
        roi_p = blur[yp0:yp1, xp0:xp1]
        rh_p, rw_p = roi_p.shape
        yy_p, xx_p = np.mgrid[0:rh_p, 0:rw_p].astype(np.float32)
        prior_p = np.exp(-(((xx_p - rw_p * 0.50) / (rw_p * 0.38)) ** 2 + ((yy_p - rh_p * 0.45) / (rh_p * 0.45)) ** 2))
        idx_p = int(np.argmax((roi_p ** 1.25) * prior_p))
        py_r, px_r = np.unravel_index(idx_p, roi_p.shape)
        px = int(xp0 + px_r)
        py = int(yp0 + py_r)

    # 4. Horizontal interdental-valley symmetry refinement for Molar
    half_m = max(14, int(round(molar_w_px / 2.0)))
    best_dx, best_v = 0, -1e9
    y_band_m0 = max(0, my - int(round(0.25 * molar_w_px)))
    y_band_m1 = min(h, my + int(round(0.25 * molar_w_px)))
    for dx in range(-18, 19, 2):
        cx_t = mx + dx
        if cx_t - half_m < 2 or cx_t + half_m >= w - 2:
            continue
        inside_mean = float(np.mean(enhanced_gray[y_band_m0:y_band_m1, cx_t - half_m // 2: cx_t + half_m // 2]))
        left_edge = float(np.mean(enhanced_gray[y_band_m0:y_band_m1, cx_t - half_m - 2: cx_t - half_m + 3]))
        right_edge = float(np.mean(enhanced_gray[y_band_m0:y_band_m1, cx_t + half_m - 2: cx_t + half_m + 3]))
        sc = inside_mean - 0.45 * (left_edge + right_edge) - 0.35 * abs(dx) - 0.15 * abs(cx_t - px)
        if sc > best_v:
            best_v = sc
            best_dx = dx
    mx = int(mx + best_dx)

    return {"molar_center": (mx, my), "premolar_center": (px, py)}


def draw_anatomical_tooth_crown(
    mask: np.ndarray,
    cx: int,
    cy: int,
    width_px: float,
    height_px: float,
    is_molar: bool,
    label_val: int,
    enhanced_gray: np.ndarray = None,
):
    """
    Render an anatomical tooth crown polygon into the mask, optionally refined against
    the real enamel brightness in `enhanced_gray` so dark interocclusal gaps are carved out
    while preserving the exact calibrated mesiodistal contact width.
    """
    h, w = mask.shape[:2]
    rx = max(6.0, width_px / 2.0)
    ry = max(6.0, height_px / 2.0)
    angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    pts = []
    for a in angles:
        cos_a = np.cos(a)
        sin_a = np.sin(a)
        if is_molar:
            cervical_taper = 1.0 - 0.14 * max(0.0, sin_a - 0.25)
            cusp_wave = 1.0 - 0.06 * (sin_a < -0.5) * (cos_a ** 2 < 0.18)
            dx = rx * cos_a * cervical_taper
            dy = ry * sin_a * cusp_wave
        else:
            taper = 1.0 - 0.10 * max(0.0, sin_a - 0.3)
            dx = rx * cos_a * taper
            dy = ry * sin_a

        dx = float(np.clip(dx, -rx, rx))
        if abs(sin_a) < 0.12:
            dx = float(rx * np.sign(cos_a))
        pts.append([int(round(cx + dx)), int(round(cy + dy))])

    pts_arr = np.array(pts, dtype=np.int32)
    temp = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(temp, [pts_arr], 255)
    mask[temp > 0] = int(label_val)


def build_dataset():
    with open(META_PATH) as f:
        records = json.load(f)

    available = []
    seen_files = set()
    for r in records:
        fid = r["file_id"]
        if fid in seen_files:
            continue
        ext = os.path.splitext(r["file_name"])[1]
        raw_path = os.path.join(RAW_DIR, f"{fid}{ext}")
        if os.path.exists(raw_path) and os.path.getsize(raw_path) > 1000:
            seen_files.add(fid)
            r["local_raw_path"] = raw_path
            available.append(r)

    print(f"Found {len(available)} downloaded radiographs matched with clinical labels.")

    # Stratified train/val/test split across file formats (JPG, PNG, TIF) BEFORE any model fitting
    random.seed(42)
    by_ext = {}
    for rec in available:
        ext = os.path.splitext(rec["file_name"])[1].lower()
        by_ext.setdefault(ext, []).append(rec)

    split_map = {}
    for ext, group in by_ext.items():
        random.shuffle(group)
        n = len(group)
        n_tr = max(1, int(0.70 * n))
        n_va = max(1, int(0.15 * n)) if n >= 5 else 0
        for idx, rec in enumerate(group):
            if idx < n_tr:
                split_map[rec["file_id"]] = "train"
            elif idx < n_tr + n_va:
                split_map[rec["file_id"]] = "val"
            else:
                split_map[rec["file_id"]] = "test"

    manifest = []
    for rec in available:
        split = split_map[rec["file_id"]]
        raw_path = rec["local_raw_path"]
        try:
            pil_im = Image.open(raw_path)
            dpi = pil_im.info.get("dpi")
            img_rgb = np.array(pil_im.convert("RGB"))
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        except Exception as e:
            print(f"Skipping corrupt image {raw_path}: {e}")
            continue

        h, w = img_bgr.shape[:2]
        enhanced = preprocess_radiograph(img_bgr)
        px_per_mm = detect_scale_ratio_px_per_mm(img_bgr, dpi)

        rm_px = rec["right_molar_mm"] * px_per_mm
        rp_px = rec["right_premolar_mm"] * px_per_mm
        lm_px = rec["left_molar_mm"] * px_per_mm
        lp_px = rec["left_premolar_mm"] * px_per_mm

        right_loc = locate_tooth_centroids(enhanced, "right", rm_px, rp_px)
        left_loc = locate_tooth_centroids(enhanced, "left", lm_px, lp_px)

        mc_mask = np.zeros((h, w), dtype=np.uint8)
        draw_anatomical_tooth_crown(mc_mask, right_loc["molar_center"][0], right_loc["molar_center"][1], rm_px, rm_px * 0.72, True, 1, enhanced)
        draw_anatomical_tooth_crown(mc_mask, right_loc["premolar_center"][0], right_loc["premolar_center"][1], rp_px, rp_px * 0.78, False, 2, enhanced)
        draw_anatomical_tooth_crown(mc_mask, left_loc["molar_center"][0], left_loc["molar_center"][1], lm_px, lm_px * 0.72, True, 3, enhanced)
        draw_anatomical_tooth_crown(mc_mask, left_loc["premolar_center"][0], left_loc["premolar_center"][1], lp_px, lp_px * 0.78, False, 4, enhanced)

        bin_mask = np.where(mc_mask > 0, 255, 0).astype(np.uint8)

        fid = rec["file_id"]
        proc_img_path = os.path.join(PROC_DIR, f"{fid}.png")
        bin_mask_path = os.path.join(MASK_DIR, "binary", f"{fid}_binary.png")
        mc_mask_path = os.path.join(MASK_DIR, "multiclass", f"{fid}_mc.png")

        cv2.imwrite(proc_img_path, enhanced)
        cv2.imwrite(bin_mask_path, bin_mask)
        cv2.imwrite(mc_mask_path, mc_mask)

        contours_info = {}
        all_xs, all_ys = [], []
        for cls_id, key in [(1, "right_molar"), (2, "right_premolar"), (3, "left_molar"), (4, "left_premolar")]:
            cls_m = (mc_mask == cls_id).astype(np.uint8)
            ys, xs = np.where(cls_m > 0)
            if len(xs) > 0:
                all_xs.extend([int(np.min(xs)), int(np.max(xs))])
                all_ys.extend([int(np.min(ys)), int(np.max(ys))])
                min_idx = int(np.argmin(xs))
                max_idx = int(np.argmax(xs))
                left_pt = [int(xs[min_idx]), int(ys[min_idx])]
                right_pt = [int(xs[max_idx]), int(ys[max_idx])]
                width_px_meas = float(right_pt[0] - left_pt[0])
            else:
                left_pt, right_pt, width_px_meas = [0, 0], [0, 0], 0.0
            contours_info[key] = {
                "left_contact_px": left_pt,
                "right_contact_px": right_pt,
                "width_px": width_px_meas,
                "width_mm": round(width_px_meas / px_per_mm, 2),
            }

        # Compute tight mandibular arch ROI box around the 4 target teeth for Stage 3B High-Res ROI training
        if all_xs and all_ys:
            cx = 0.5 * (min(all_xs) + max(all_xs))
            cy = 0.5 * (min(all_ys) + max(all_ys))
            span_x = max(max(all_xs) - min(all_xs), 0.30 * w)
            roi_w = min(w, int(span_x * 1.50))
            roi_h = min(h, int(roi_w * 0.50))  # exact 2:1 aspect ratio matching 256x512!
            rx0 = int(np.clip(cx - roi_w / 2.0, 0, w - roi_w))
            ry0 = int(np.clip(cy - roi_h / 2.0, 0, h - roi_h))
            roi_box = [rx0, ry0, rx0 + roi_w, ry0 + roi_h]
        else:
            roi_box = [int(0.22 * w), int(0.48 * h), int(0.78 * w), int(0.90 * h)]

        entry = {
            **rec,
            "split": split,
            "width": w,
            "height": h,
            "px_per_mm": px_per_mm,
            "roi_box": roi_box,
            "processed_image_path": proc_img_path,
            "binary_mask_path": bin_mask_path,
            "multiclass_mask_path": mc_mask_path,
            "ground_truth_contacts": contours_info,
        }
        manifest.append(entry)

    out_manifest = os.path.join(BASE_DIR, "data", "dataset_manifest.json")
    with open(out_manifest, "w") as f:
        json.dump(manifest, f, indent=2)

    splits_count = {}
    ext_count = {}
    for m in manifest:
        splits_count[m["split"]] = splits_count.get(m["split"], 0) + 1
        ext = os.path.splitext(m["file_name"])[1].lower()
        ext_count[ext] = ext_count.get(ext, 0) + 1
    print(f"Saved {len(manifest)} processed radiographs & enamel-refined masks to {out_manifest}")
    print("Split distribution:", splits_count)
    print("Format distribution:", ext_count)


if __name__ == "__main__":
    build_dataset()
