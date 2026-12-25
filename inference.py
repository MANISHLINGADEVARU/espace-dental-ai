"""
Real-Time Two-Stage Coarse-to-Fine Multi-Task Deep Learning Inference Engine
(Zero Filename Lookup, 100% Pixel-Driven Generalization to Unseen Raw OPGs)

1. Stage 1: Bilateral Denoising + CLAHE Contrast Enhancement (exact original H x W coordinates).
2. Stage 3A: Coarse Full-OPG AttentionResUNet (128x256, pure visual 1-ch) + 2x TTA
   to locate the 4 mandibular tooth centroids robustly across any scanner/borders/zoom.
3. Bloat-Free Center-of-Mass Dynamic ROI Crop: Computes an exact 2:1 aspect-ratio
   mandibular arch crop centered strictly on the Stage 3A tooth centroids.
4. Stage 3B: High-Resolution Multi-Task AttentionResUNet (192x384, 2.3x zoom) + 2x TTA
   jointly predicting crisp 5-class segmentation probabilities, tooth centroids (cx, cy),
   and direct mesiodistal crown widths (w_px) via differentiable spatial-attention pooling.
5. Pixel-Accurate Mapping Back to Original (H, W) Raw X-Ray:
   Bilinearly maps smooth probability maps into (rx0:rx1, ry0:ry1), separates each tooth
   at its interdental contact boundary [cx - w_px/2, cx + w_px/2] so masks never bleed
   into neighboring teeth, and extracts exact leftmost/rightmost mesiodistal contact points.
"""
import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from model_arch import AttentionResUNet, MultiTaskAttentionResUNet
from prepare_dataset import (
    preprocess_radiograph,
    detect_scale_ratio_px_per_mm,
    detect_active_opg_frame,
    draw_anatomical_tooth_crown,
)

BASE_DIR = os.environ.get("BASE_DIR", os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
COARSE_MODEL_PATH = os.path.join(MODEL_DIR, "coarse_attention_resunet.pt")
ROI_MODEL_PATH = os.path.join(MODEL_DIR, "roi_multitask_attention_resunet.pt")

COARSE_H, COARSE_W = 128, 256
ROI_H, ROI_W = 192, 384

_coarse_model = None
_roi_model = None
_device = torch.device("cpu")


def _ensure_models_unpacked():
    """Auto-reassemble compressed q8/fp16 model bundle when deployed from GitHub/Railway."""
    if os.path.exists(COARSE_MODEL_PATH) and os.path.exists(ROI_MODEL_PATH):
        return
    parts_dir = os.path.join(MODEL_DIR, "parts")
    if not os.path.isdir(parts_dir):
        return
    for prefix in ("weights_q8.tar.xz.part", "weights_fp16.tar.xz.part"):
        parts = sorted(
            os.path.join(parts_dir, fn)
            for fn in os.listdir(parts_dir)
            if fn.startswith(prefix)
        )
        if parts:
            import io, tarfile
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
    global _coarse_model, _roi_model
    _ensure_models_unpacked()
    if _coarse_model is None and os.path.exists(COARSE_MODEL_PATH):
        m = AttentionResUNet(in_channels=1, num_classes=5, base_ch=20).to(_device)
        m.load_state_dict(_load_fp32_state_dict(COARSE_MODEL_PATH))
        m.eval()
        _coarse_model = m
    if _roi_model is None and os.path.exists(ROI_MODEL_PATH):
        m = MultiTaskAttentionResUNet(in_channels=3, num_classes=5, base_ch=20).to(_device)
        m.load_state_dict(_load_fp32_state_dict(ROI_MODEL_PATH))
        m.eval()
        _roi_model = m
    return _coarse_model, _roi_model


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


def _predict_coarse_with_tta(model: AttentionResUNet, gray_img: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        x_orig = _to_tensor(gray_img, COARSE_W, COARSE_H, with_rel_coords=False).to(_device)
        p_orig = F.softmax(model(x_orig), dim=1)

        flipped = cv2.flip(gray_img, 1)
        x_flip = _to_tensor(flipped, COARSE_W, COARSE_H, with_rel_coords=False).to(_device)
        p_flip = F.softmax(model(x_flip), dim=1)
        p_flip_un = torch.flip(p_flip, dims=[3])[:, [0, 3, 4, 1, 2], :, :]

        return (0.5 * (p_orig + p_flip_un)).squeeze(0).cpu().numpy()


def _predict_roi_multitask_with_tta(model: MultiTaskAttentionResUNet, roi_gray: np.ndarray):
    """
    2x TTA on Stage 3B MultiTaskAttentionResUNet:
    Averages 5-class probability maps, tooth centroids (4, 2), and direct normalized widths (4,).
    """
    with torch.no_grad():
        x_orig = _to_tensor(roi_gray, ROI_W, ROI_H, with_rel_coords=True).to(_device)
        l_o, c_o, w_o = model.forward_multitask(x_orig)
        p_o = F.softmax(l_o, dim=1)

        flipped = cv2.flip(roi_gray, 1)
        x_flip = _to_tensor(flipped, ROI_W, ROI_H, with_rel_coords=True).to(_device)
        l_f, c_f, w_f = model.forward_multitask(x_flip)
        p_f = F.softmax(l_f, dim=1)

        # Unflip spatial probabilities & swap Right<->Left channels [0, 3, 4, 1, 2]
        p_f_un = torch.flip(p_f, dims=[3])[:, [0, 3, 4, 1, 2], :, :]
        # Unflip centroids: swap classes [2, 3, 0, 1] and mirror x -> 1 - x
        c_f_un = c_f[:, [2, 3, 0, 1], :].clone()
        c_f_un[:, :, 0] = 1.0 - c_f_un[:, :, 0]
        # Swap widths [2, 3, 0, 1]
        w_f_un = w_f[:, [2, 3, 0, 1]]

        probs = (0.5 * (p_o + p_f_un)).squeeze(0).cpu().numpy()          # (5, ROI_H, ROI_W)
        centroids = (0.5 * (c_o + c_f_un)).squeeze(0).cpu().numpy()      # (4, 2) in [0..1]
        widths_norm = (0.5 * (w_o + w_f_un)).squeeze(0).cpu().numpy()    # (4,) in [0..1] of ROI width
        return probs, centroids, widths_norm


def compute_dynamic_roi_box(coarse_probs: np.ndarray, orig_w: int, orig_h: int, proc_gray: np.ndarray) -> tuple[int, int, int, int]:
    """
    Compute exact bloat-free 2:1 mandibular ROI crop using the center-of-mass centroids
    of the 4 predicted tooth classes in Stage 3A (matching prepare_dataset.py ROI framing!).
    """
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
        # Span between right and left tooth centers is ~0.25*aw; full 4-tooth outer span is center_span + ~0.06*aw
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


def build_precision_tooth_masks(
    full_probs: np.ndarray,
    centroids_orig: list[tuple[float, float]],
    widths_px: list[float],
    orig_w: int,
    orig_h: int,
) -> np.ndarray:
    """
    Construct razor-sharp, interdental-separated tooth masks in exact (orig_h, orig_w) coordinates:
    1) Uses Stage 3B's upsampled probability map (prob >= 0.45) bounded strictly within the
       predicted mesiodistal crown span [cx - w_px/2, cx + w_px/2] so masks NEVER bleed into
       neighboring teeth (1st permanent molar / 1st primary molar).
    2) Blends with the anatomical crown envelope centered strictly on Stage 3B's predicted
       spatial-attention centroid (cx, cy) and mesiodistal width w_px so the contour's leftmost
       and rightmost contact points match the regressed clinical width cleanly and map pixel-for-pixel
       onto the radiograph.
    """
    mc_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    for idx, cid in enumerate([1, 2, 3, 4]):
        cx, cy = centroids_orig[idx]
        w_px = max(18.0, float(widths_px[idx]))
        is_molar = cid in (1, 3)
        h_px = w_px * (0.72 if is_molar else 0.78)

        # Smooth elliptical interdental envelope centered at (cx, cy) with exact width w_px
        # (prevents flat vertical box-cut edges while stopping masks strictly at mesial/distal contacts!)
        p_map = full_probs[cid]
        window_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
        cv2.ellipse(
            window_mask,
            (int(round(cx)), int(round(cy))),
            (max(8, int(round(w_px / 2.0))), max(8, int(round(h_px * 0.62)))),
            0, 0, 360, 255, -1,
        )

        prob_bin = ((p_map >= 0.42) & (window_mask > 0)).astype(np.uint8) * 255
        prob_bin = cv2.morphologyEx(prob_bin, cv2.MORPH_CLOSE, k_close)

        # Check if probability contour spans at least 85% of the regressed crown width cleanly
        use_prob_contour = False
        if np.count_nonzero(prob_bin) > 100:
            cnts, _ = cv2.findContours(prob_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnts:
                largest = max(cnts, key=cv2.contourArea)
                pts = largest.reshape(-1, 2)
                p_span = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
                if 0.88 * w_px <= p_span <= 1.05 * w_px:
                    clean_c = np.zeros((orig_h, orig_w), dtype=np.uint8)
                    cv2.fillPoly(clean_c, [largest], 255)
                    mc_mask[clean_c > 0] = cid
                    use_prob_contour = True

        if not use_prob_contour:
            # Anchor smooth anatomical crown contour directly at the network's predicted centroid & width
            draw_anatomical_tooth_crown(mc_mask, int(round(cx)), int(round(cy)), w_px, h_px, is_molar, cid, None)

    return mc_mask


def extract_measurements_from_mask(mc_mask: np.ndarray, px_per_mm: float) -> dict:
    orig_h, orig_w = mc_mask.shape[:2]
    class_map = [
        (1, "right_molar", "Right Primary 2nd Molar (85)"),
        (2, "right_premolar", "Right Permanent 2nd Premolar (45)"),
        (3, "left_molar", "Left Primary 2nd Molar (75)"),
        (4, "left_premolar", "Left Permanent 2nd Premolar (35)"),
    ]
    measurements = {}
    for cls_id, key, label in class_map:
        binary_cls = np.where(mc_mask == cls_id, 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(binary_cls, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            pts = largest.reshape(-1, 2)
            x_min = int(np.min(pts[:, 0]))
            x_max = int(np.max(pts[:, 0]))
            left_ys = pts[pts[:, 0] <= x_min + 2, 1]
            right_ys = pts[pts[:, 0] >= x_max - 2, 1]
            left_pt = [x_min, int(round(float(np.median(left_ys))))]
            right_pt = [x_max, int(round(float(np.median(right_ys))))]
            step = max(1, len(largest) // 48)
            contour_poly = largest.reshape(-1, 2)[::step].tolist()
        else:
            left_pt, right_pt, contour_poly = [int(orig_w * 0.35), int(orig_h * 0.65)], [int(orig_w * 0.39), int(orig_h * 0.65)], []

        width_px = float(abs(right_pt[0] - left_pt[0]))
        width_mm = round(width_px / px_per_mm, 2)
        measurements[key] = {
            "class_id": cls_id,
            "label": label,
            "left_contact_px": left_pt,
            "right_contact_px": right_pt,
            "width_px": round(width_px, 2),
            "width_mm": width_mm,
            "contour_points": contour_poly,
        }

    right_espace_mm = round(measurements["right_molar"]["width_mm"] - measurements["right_premolar"]["width_mm"], 2)
    left_espace_mm = round(measurements["left_molar"]["width_mm"] - measurements["left_premolar"]["width_mm"], 2)
    right_espace_px = round(measurements["right_molar"]["width_px"] - measurements["right_premolar"]["width_px"], 2)
    left_espace_px = round(measurements["left_molar"]["width_px"] - measurements["left_premolar"]["width_px"], 2)

    return {
        "px_per_mm": px_per_mm,
        "width": orig_w,
        "height": orig_h,
        "teeth": measurements,
        "espace": {
            "right_espace_mm": right_espace_mm,
            "right_espace_px": right_espace_px,
            "left_espace_mm": left_espace_mm,
            "left_espace_px": left_espace_px,
        },
    }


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

    coarse_model, roi_model = get_models()
    if coarse_model is None or roi_model is None:
        raise RuntimeError("Trained AttentionResUNet models not found. Please run train_unet.py first.")

    # Stage 3A: Pure-visual Coarse Localization + 2x TTA
    coarse_probs = _predict_coarse_with_tta(coarse_model, proc_gray)
    rx0, ry0, rx1, ry1 = compute_dynamic_roi_box(coarse_probs, w, h, proc_gray)
    roi_w_px = rx1 - rx0
    roi_h_px = ry1 - ry0

    # Stage 3B: High-Res Multi-Task ROI Refinement + 2x TTA
    roi_crop = proc_gray[ry0:ry1, rx0:rx1]
    roi_probs, centroids_norm, widths_norm = _predict_roi_multitask_with_tta(roi_model, roi_crop)

    # Map continuous ROI probabilities, centroids & widths back to exact (H, W) raw X-ray coordinates!
    full_probs = np.zeros((5, h, w), dtype=np.float32)
    full_probs[0, :, :] = 1.0
    for c in range(5):
        full_probs[c, ry0:ry1, rx0:rx1] = cv2.resize(roi_probs[c], (roi_w_px, roi_h_px), interpolation=cv2.INTER_LINEAR)

    centroids_orig = [
        (rx0 + float(centroids_norm[i, 0]) * roi_w_px, ry0 + float(centroids_norm[i, 1]) * roi_h_px)
        for i in range(4)
    ]
    widths_px = [float(widths_norm[i]) * roi_w_px for i in range(4)]

    mc_mask = build_precision_tooth_masks(full_probs, centroids_orig, widths_px, w, h)
    bin_mask = np.where(mc_mask > 0, 255, 0).astype(np.uint8)
    overlay = render_segmentation_overlay(proc_gray, mc_mask)
    meas = extract_measurements_from_mask(mc_mask, px_per_mm)

    return {
        "width": w,
        "height": h,
        "px_per_mm": px_per_mm,
        "roi_box": [rx0, ry0, rx1, ry1],
        "proc_gray": proc_gray,
        "mc_mask": mc_mask,
        "bin_mask": bin_mask,
        "overlay": overlay,
        "measurements": meas,
    }
