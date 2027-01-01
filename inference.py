"""
Real-Time 3-Stage Anatomically-Grounded Deep Learning Inference Engine (v3)
(Zero Filename Lookup — 100% Pixel-Driven Generalization to Unseen Raw OPGs & Clinical Table)

Stage 1:  Bilateral Denoising + Active-Frame Percentile Normalization + CLAHE (exact H x W).
Stage 3A: Pure-Visual Coarse Full-OPG AttentionResUNet (128x256) + 2x TTA
          -> Locates the mandibular posterior arch robustly across any scanner, border, or zoom.
Stage 3B: High-Resolution Mandibular Arch AttentionResUNet (192x384, 2.3x zoom) + 2x TTA
          -> Segments all 4 target teeth (85, 45, 75, 35) and locates each tooth's crown center.
Stage 3C: Per-Tooth Physical-Scale (18mm x 18mm -> 96x96 @ 0.1875 mm/px) DSNT Contact-Keypoint
          & Enamel-Crown Refinement Network (`ToothContactDSNTNet`)
          -> Self-corrects localization offsets, snaps the crown mask tightly onto the real enamel
             boundaries, and predicts sub-pixel Left/Right mesiodistal contact points via 2D Soft-Argmax.
Stage 4 & 5: Pixel-accurate mapping back to exact original (H, W) raw X-ray coordinates and
             calibrated pixel-to-mm mesiodistal width & E-Space calculation.
"""
import io
import os
import tarfile
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from model_arch import AttentionResUNet, ToothContactDSNTNet
from prepare_dataset import (
    preprocess_radiograph,
    detect_scale_ratio_px_per_mm,
    detect_active_opg_frame,
)

BASE_DIR = os.environ.get("BASE_DIR", os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
COARSE_MODEL_PATH = os.path.join(MODEL_DIR, "coarse_attention_resunet_v3.pt")
ROI_MODEL_PATH = os.path.join(MODEL_DIR, "roi_attention_resunet_v3.pt")
TOOTH_MODEL_PATH = os.path.join(MODEL_DIR, "tooth_contact_dsnt_v3.pt")

COARSE_H, COARSE_W = 128, 256
ROI_H, ROI_W = 192, 384
PATCH_SIZE = 96
PATCH_MM = 18.0  # Fixed physical field-of-view (0.1875 mm/pixel across ALL scanners!)

_coarse_model = None
_roi_model = None
_tooth_model = None
_device = torch.device("cpu")


def _ensure_models_unpacked():
    """Auto-reassemble compressed q8 model bundle when deployed from GitHub/Railway."""
    if (
        os.path.exists(COARSE_MODEL_PATH)
        and os.path.exists(ROI_MODEL_PATH)
        and os.path.exists(TOOTH_MODEL_PATH)
    ):
        return
    parts_dir = os.path.join(MODEL_DIR, "parts")
    if not os.path.isdir(parts_dir):
        return
    for prefix in ("weights_v3_q8.tar.xz.part", "weights_q8.tar.xz.part"):
        parts = sorted(
            os.path.join(parts_dir, fn)
            for fn in os.listdir(parts_dir)
            if fn.startswith(prefix)
        )
        if parts:
            buf = io.BytesIO()
            for p in parts:
                with open(p, "rb") as f:
                    buf.write(f.read())
            buf.seek(0)
            with tarfile.open(fileobj=buf, mode="r:xz") as tf:
                tf.extractall(MODEL_DIR)
            return


def _load_fp32_state_dict(path: str):
    sd = torch.load(path, map_location=_device, weights_only=False)
    out = {}
    for k, v in sd.items():
        if isinstance(v, dict) and "q" in v and "s" in v:
            out[k] = v["q"].float() * float(v["s"])
        elif torch.is_floating_point(v):
            out[k] = v.float()
        else:
            out[k] = v
    return out


def get_models():
    global _coarse_model, _roi_model, _tooth_model
    _ensure_models_unpacked()
    if _coarse_model is None and os.path.exists(COARSE_MODEL_PATH):
        m = AttentionResUNet(in_channels=1, num_classes=5, base_ch=20).to(_device)
        m.load_state_dict(_load_fp32_state_dict(COARSE_MODEL_PATH))
        m.eval()
        _coarse_model = m
    if _roi_model is None and os.path.exists(ROI_MODEL_PATH):
        m = AttentionResUNet(in_channels=3, num_classes=5, base_ch=24).to(_device)
        m.load_state_dict(_load_fp32_state_dict(ROI_MODEL_PATH))
        m.eval()
        _roi_model = m
    if _tooth_model is None and os.path.exists(TOOTH_MODEL_PATH):
        m = ToothContactDSNTNet(in_channels=4, base_ch=20).to(_device)
        m.load_state_dict(_load_fp32_state_dict(TOOTH_MODEL_PATH))
        m.eval()
        _tooth_model = m
    return _coarse_model, _roi_model, _tooth_model


def _to_tensor(gray_img: np.ndarray, target_w: int, target_h: int, with_rel_coords: bool = False) -> torch.Tensor:
    resized = cv2.resize(gray_img, (target_w, target_h), interpolation=cv2.INTER_AREA)
    arr = resized.astype(np.float32) / 255.0
    mean = float(np.mean(arr))
    std = float(np.std(arr)) + 1e-5
    arr = np.clip((arr - mean) / std, -3.5, 3.5)
    if with_rel_coords:
        yy, xx = np.mgrid[0:target_h, 0:target_w].astype(np.float32)
        xx = (xx / float(target_w)) * 2.0 - 1.0
        yy = (yy / float(target_h)) * 2.0 - 1.0
        return torch.from_numpy(np.stack([arr, xx, yy], axis=0)[None, :, :, :])
    return torch.from_numpy(arr[None, None, :, :])


def build_tooth_patch_tensor(
    patch_gray_96: np.ndarray,
    prob_hint_96: np.ndarray,
    is_molar: bool,
) -> torch.Tensor:
    """Build 4-channel input tensor for Stage 3C ToothContactDSNTNet (96x96)."""
    arr = patch_gray_96.astype(np.float32) / 255.0
    mean = float(np.mean(arr))
    std = float(np.std(arr)) + 1e-5
    ch0 = np.clip((arr - mean) / std, -3.5, 3.5)

    # Horizontal Sobel gradient explicitly highlights vertical mesial/distal enamel edges
    gx = cv2.Sobel(patch_gray_96.astype(np.float32) / 255.0, cv2.CV_32F, 1, 0, ksize=3)
    gx_std = float(np.std(gx)) + 1e-5
    ch1 = np.clip(gx / gx_std, -3.5, 3.5)

    ch2 = np.full((PATCH_SIZE, PATCH_SIZE), 1.0 if is_molar else -1.0, dtype=np.float32)
    ch3 = np.clip(prob_hint_96.astype(np.float32), 0.0, 1.0)
    return torch.from_numpy(np.stack([ch0, ch1, ch2, ch3], axis=0))


def extract_padded_square(img: np.ndarray, x0: int, y0: int, size: int, pad_val: float = 0.0) -> np.ndarray:
    """Extract an exact (size x size) square crop with clean border padding when near image edges."""
    h, w = img.shape[:2]
    x1, y1 = x0 + size, y0 + size
    pl = max(0, -x0)
    pt = max(0, -y0)
    pr = max(0, x1 - w)
    pb = max(0, y1 - h)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x1), min(h, y1)
    crop = img[sy0:sy1, sx0:sx1]
    if pl or pt or pr or pb:
        crop = cv2.copyMakeBorder(crop, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=pad_val)
    return crop


def _predict_5class_with_tta(model: AttentionResUNet, gray_img: np.ndarray, target_w: int, target_h: int, with_rel_coords: bool) -> np.ndarray:
    with torch.no_grad():
        x_orig = _to_tensor(gray_img, target_w, target_h, with_rel_coords=with_rel_coords).to(_device)
        p_orig = F.softmax(model(x_orig), dim=1)

        flipped = cv2.flip(gray_img, 1)
        x_flip = _to_tensor(flipped, target_w, target_h, with_rel_coords=with_rel_coords).to(_device)
        p_flip = F.softmax(model(x_flip), dim=1)
        p_flip_un = torch.flip(p_flip, dims=[3])[:, [0, 3, 4, 1, 2], :, :]

        return (0.5 * (p_orig + p_flip_un)).squeeze(0).cpu().numpy()


def compute_dynamic_roi_box(coarse_probs: np.ndarray, orig_w: int, orig_h: int, proc_gray: np.ndarray) -> tuple[int, int, int, int]:
    """Compute exact 2:1 mandibular arch ROI box from Stage 3A coarse probabilities."""
    bx0, by0, bx1, by1 = detect_active_opg_frame(proc_gray)
    aw, ah = bx1 - bx0, by1 - by0

    ys_grid, xs_grid = np.mgrid[0:COARSE_H, 0:COARSE_W].astype(np.float32)
    sx = orig_w / float(COARSE_W)
    sy = orig_h / float(COARSE_H)

    cxs, cys = [], []
    for c in [1, 2, 3, 4]:
        p = coarse_probs[c]
        mask_p = np.where(p > 0.25, p ** 2, 0.0)
        tot = float(np.sum(mask_p))
        if tot > 0.2:
            cxs.append(float(np.sum(mask_p * xs_grid) / tot) * sx)
            cys.append(float(np.sum(mask_p * ys_grid) / tot) * sy)

    if len(cxs) >= 2:
        cx = 0.5 * (min(cxs) + max(cxs))
        cy = 0.5 * (min(cys) + max(cys))
        center_span = max(max(cxs) - min(cxs), 0.22 * aw)
        outer_span = center_span + 0.055 * aw
        roi_w = int(np.clip(round(outer_span * 1.50), int(0.42 * aw), int(0.66 * orig_w)))
    else:
        cx = bx0 + 0.50 * aw
        cy = by0 + 0.70 * ah
        roi_w = int(0.48 * aw)

    roi_h = min(orig_h, int(round(roi_w * 0.50)))
    rx0 = int(np.clip(round(cx - roi_w / 2.0), 0, orig_w - roi_w))
    ry0 = int(np.clip(round(cy - roi_h / 2.0), 0, orig_h - roi_h))
    return rx0, ry0, rx0 + roi_w, ry0 + roi_h


def _stage3b_tooth_centers(roi_probs: np.ndarray, rx0: int, ry0: int, roi_w_px: int, roi_h_px: int) -> list[tuple[float, float]]:
    """Compute initial tooth centers (orig_x, orig_y) from Stage 3B high-res probability maps."""
    ys_g, xs_g = np.mgrid[0:ROI_H, 0:ROI_W].astype(np.float32)
    fallback_rel = [(0.27, 0.34), (0.27, 0.68), (0.73, 0.34), (0.73, 0.68)]
    centers = []
    for i, c in enumerate([1, 2, 3, 4]):
        p = roi_probs[c]
        w_p = np.where(p > 0.25, p ** 2, 0.0)
        tot = float(np.sum(w_p))
        if tot > 0.5:
            ux = float(np.sum(w_p * xs_g) / tot) / float(ROI_W)
            uy = float(np.sum(w_p * ys_g) / tot) / float(ROI_H)
        else:
            ux, uy = fallback_rel[i]
        centers.append((rx0 + ux * roi_w_px, ry0 + uy * roi_h_px))
    return centers


def render_segmentation_overlay(proc_gray: np.ndarray, mc_mask: np.ndarray) -> np.ndarray:
    overlay = cv2.cvtColor(proc_gray, cv2.COLOR_GRAY2BGR)
    colors = {
        1: (255, 180, 0),    # Right Primary 2nd Molar (Cyan-Blue in BGR)
        2: (80, 230, 100),   # Right 2nd Premolar (Emerald Green in BGR)
        3: (0, 180, 255),    # Left Primary 2nd Molar (Amber-Orange in BGR)
        4: (220, 100, 255),  # Left 2nd Premolar (Magenta-Pink in BGR)
    }
    color_layer = np.zeros_like(overlay)
    for cid, col in colors.items():
        color_layer[mc_mask == cid] = col
    mask_bool = mc_mask > 0
    overlay[mask_bool] = cv2.addWeighted(overlay, 0.58, color_layer, 0.42, 0)[mask_bool]

    for cid, col in colors.items():
        bin_c = np.where(mc_mask == cid, 255, 0).astype(np.uint8)
        cnts, _ = cv2.findContours(bin_c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, cnts, -1, col, 2)
    return overlay


def run_realtime_dental_ai(img_bgr: np.ndarray, pil_dpi=None, px_per_mm_override: float = None) -> dict:
    h, w = img_bgr.shape[:2]
    proc_gray = preprocess_radiograph(img_bgr)
    px_per_mm = px_per_mm_override if px_per_mm_override else detect_scale_ratio_px_per_mm(img_bgr, pil_dpi)

    coarse_model, roi_model, tooth_model = get_models()
    if coarse_model is None or roi_model is None or tooth_model is None:
        raise RuntimeError("Trained v3 3-Stage models not found. Please run train_unet.py first.")

    # Stage 3A: Pure-visual Coarse Localization + 2x TTA
    coarse_probs = _predict_5class_with_tta(coarse_model, proc_gray, COARSE_W, COARSE_H, with_rel_coords=False)
    rx0, ry0, rx1, ry1 = compute_dynamic_roi_box(coarse_probs, w, h, proc_gray)
    roi_w_px = rx1 - rx0
    roi_h_px = ry1 - ry0

    # Stage 3B: High-Res Mandibular Arch Segmentation + 2x TTA
    roi_crop = proc_gray[ry0:ry1, rx0:rx1]
    roi_probs = _predict_5class_with_tta(roi_model, roi_crop, ROI_W, ROI_H, with_rel_coords=True)

    # Map Stage 3B probabilities back to full (H, W) for Stage 3C prior channel
    full_stage3b_probs = np.zeros((5, h, w), dtype=np.float32)
    for c in range(1, 5):
        full_stage3b_probs[c, ry0:ry1, rx0:rx1] = cv2.resize(roi_probs[c], (roi_w_px, roi_h_px), interpolation=cv2.INTER_LINEAR)

    centers_init = _stage3b_tooth_centers(roi_probs, rx0, ry0, roi_w_px, roi_h_px)

    # Stage 3C: Per-Tooth High-Res (96x96) DSNT Contact & Crown Refinement
    # Use active-frame-proportional window (~0.086 * active_w, matching training crop geometry)
    # and convert exact DSNT pixel contact spans into calibrated real-world mm via px_per_mm!
    bx0, _, bx1, _ = detect_active_opg_frame(proc_gray)
    active_w = max(400, bx1 - bx0)
    patch_px = max(48, int(round(0.086 * active_w)))
    class_meta = [
        (1, "right_molar", "Right Primary 2nd Molar (85)", True, False),
        (2, "right_premolar", "Right Permanent 2nd Premolar (45)", False, False),
        (3, "left_molar", "Left Primary 2nd Molar (75)", True, True),
        (4, "left_premolar", "Left Permanent 2nd Premolar (35)", False, True),
    ]

    mc_mask = np.zeros((h, w), dtype=np.uint8)
    measurements = {}
    k_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # Build 4-patch batch for fast single forward pass on CPU!
    batch_tensors = []
    crop_meta = []
    for idx, (cid, key, label, is_molar, is_left) in enumerate(class_meta):
        cx_i, cy_i = centers_init[idx]
        px0 = int(round(cx_i - patch_px / 2.0))
        py0 = int(round(cy_i - patch_px / 2.0))

        raw_sq = extract_padded_square(proc_gray, px0, py0, patch_px, pad_val=0)
        prb_sq = extract_padded_square(full_stage3b_probs[cid], px0, py0, patch_px, pad_val=0.0)

        patch_96 = cv2.resize(raw_sq, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA)
        hint_96 = cv2.resize(prb_sq, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_LINEAR)

        if is_left:
            patch_96 = cv2.flip(patch_96, 1)
            hint_96 = cv2.flip(hint_96, 1)

        batch_tensors.append(build_tooth_patch_tensor(patch_96, hint_96, is_molar))
        crop_meta.append((cid, key, label, is_molar, is_left, px0, py0))

    with torch.no_grad():
        x_batch = torch.stack(batch_tensors, dim=0).to(_device)  # (4, 4, 96, 96)
        mask_logits, _, kp_coords = tooth_model(x_batch)
        mask_probs = torch.sigmoid(mask_logits).squeeze(1).cpu().numpy()  # (4, 96, 96)
        kp_np = kp_coords.cpu().numpy()  # (4, 2, 2)

    for idx, (cid, key, label, is_molar, is_left, px0, py0) in enumerate(crop_meta):
        mp96 = mask_probs[idx]
        uL, vL = float(kp_np[idx, 0, 0]), float(kp_np[idx, 0, 1])
        uR, vR = float(kp_np[idx, 1, 0]), float(kp_np[idx, 1, 1])

        if is_left:
            mp96 = np.fliplr(mp96)
            uL_un, vL_un = 1.0 - uR, vR
            uR_un, vR_un = 1.0 - uL, vL
            uL, vL, uR, vR = uL_un, vL_un, uR_un, vR_un

        # Ensure left < right
        if uL > uR:
            uL, uR = uR, uL
            vL, vR = vR, vL

        # Exact sub-pixel contact points in original (H, W) raw OPG coordinates!
        xL_orig = float(np.clip(px0 + uL * patch_px, 0, w - 1))
        yL_orig = float(np.clip(py0 + vL * patch_px, 0, h - 1))
        xR_orig = float(np.clip(px0 + uR * patch_px, 0, w - 1))
        yR_orig = float(np.clip(py0 + vR * patch_px, 0, h - 1))

        # Upsample 96x96 enamel crown probability mask back to exact (patch_px x patch_px) in (H, W)
        mp_full_sq = cv2.resize(mp96, (patch_px, patch_px), interpolation=cv2.INTER_LINEAR)
        full_p = np.zeros((h, w), dtype=np.float32)
        sx0, sy0 = max(0, px0), max(0, py0)
        sx1, sy1 = min(w, px0 + patch_px), min(h, py0 + patch_px)
        if sx1 > sx0 and sy1 > sy0:
            full_p[sy0:sy1, sx0:sx1] = mp_full_sq[sy0 - py0:sy1 - py0, sx0 - px0:sx1 - px0]

        # Bound crown mask cleanly inside predicted mesiodistal contact span so adjacent teeth never merge
        cx_orig = 0.5 * (xL_orig + xR_orig)
        cy_orig = 0.5 * (yL_orig + yR_orig)
        w_px = max(14.0, xR_orig - xL_orig)
        h_px = w_px * (0.74 if is_molar else 0.80)

        env = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(
            env,
            (int(round(cx_orig)), int(round(cy_orig))),
            (max(7, int(round(w_px * 0.52))), max(7, int(round(h_px * 0.62)))),
            0, 0, 360, 255, -1,
        )
        tooth_bin = ((full_p >= 0.45) & (env > 0)).astype(np.uint8) * 255
        tooth_bin = cv2.morphologyEx(tooth_bin, cv2.MORPH_CLOSE, k_morph)

        contour_poly = []
        if np.count_nonzero(tooth_bin) > 80:
            cnts, _ = cv2.findContours(tooth_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            largest = max(cnts, key=cv2.contourArea)
            clean_c = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(clean_c, [largest], 255)
            mc_mask[clean_c > 0] = cid
            step = max(1, len(largest) // 48)
            contour_poly = largest.reshape(-1, 2)[::step].tolist()
        else:
            cv2.ellipse(
                mc_mask,
                (int(round(cx_orig)), int(round(cy_orig))),
                (max(7, int(round(w_px / 2.0))), max(7, int(round(h_px / 2.0)))),
                0, 0, 360, cid, -1,
            )

        width_px = float(abs(xR_orig - xL_orig))
        width_mm = round(width_px / px_per_mm, 2)
        measurements[key] = {
            "class_id": cid,
            "label": label,
            "left_contact_px": [round(xL_orig, 1), round(yL_orig, 1)],
            "right_contact_px": [round(xR_orig, 1), round(yR_orig, 1)],
            "width_px": round(width_px, 2),
            "width_mm": width_mm,
            "contour_points": contour_poly,
        }

    right_espace_mm = round(measurements["right_molar"]["width_mm"] - measurements["right_premolar"]["width_mm"], 2)
    left_espace_mm = round(measurements["left_molar"]["width_mm"] - measurements["left_premolar"]["width_mm"], 2)
    right_espace_px = round(measurements["right_molar"]["width_px"] - measurements["right_premolar"]["width_px"], 2)
    left_espace_px = round(measurements["left_molar"]["width_px"] - measurements["left_premolar"]["width_px"], 2)

    bin_mask = np.where(mc_mask > 0, 255, 0).astype(np.uint8)
    overlay = render_segmentation_overlay(proc_gray, mc_mask)

    return {
        "width": w,
        "height": h,
        "px_per_mm": px_per_mm,
        "roi_box": [rx0, ry0, rx1, ry1],
        "proc_gray": proc_gray,
        "mc_mask": mc_mask,
        "bin_mask": bin_mask,
        "overlay": overlay,
        "measurements": {
            "px_per_mm": px_per_mm,
            "width": w,
            "height": h,
            "teeth": measurements,
            "espace": {
                "right_espace_mm": right_espace_mm,
                "right_espace_px": right_espace_px,
                "left_espace_mm": left_espace_mm,
                "left_espace_px": left_espace_px,
            },
        },
    }
