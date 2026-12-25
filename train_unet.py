"""
Stage 3 & 4: Sufficient Deep Learning Training & Honest Held-Out Test Evaluation
Trains the upgraded Two-Stage Coarse-to-Fine Multi-Task Attention Residual U-Net:
  - Stage 3A (`models/coarse_attention_resunet.pt`):
      Pure visual 1-ch AttentionResUNet + ASPP (128x256) trained with Unweighted CE +
      Precision-Weighted Tversky Loss (alpha=0.60, beta=0.40) and heavy shift/scale/rot/H-flip/border augs.
  - Stage 3B (`models/roi_multitask_attention_resunet.pt`):
      High-resolution 3-ch MultiTaskAttentionResUNet (192x384 on 2.3x zoomed mandibular arch)
      jointly trained with:
        1. Unweighted Cross-Entropy + Precision-Weighted Tversky Loss (sharp, bloat-free tooth masks!)
        2. Differentiable Spatial-Attention Centroid Smooth-L1 Loss (centers masks dead-on each tooth!)
        3. Direct Mesiodistal Width & E-Space Smooth-L1 Loss (directly optimizes mm accuracy on unseen OPGs!)
Evaluates TRUE end-to-end unseen-image inference (`run_realtime_dental_ai`) on all 29 Held-Out Test OPGs.
"""
import json
import os
import random
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from model_arch import AttentionResUNet, MultiTaskAttentionResUNet
from inference import (
    COARSE_H, COARSE_W, ROI_H, ROI_W,
    COARSE_MODEL_PATH, ROI_MODEL_PATH,
    run_realtime_dental_ai,
)

BASE_DIR = os.environ.get("BASE_DIR", os.path.dirname(os.path.abspath(__file__)))
MANIFEST_PATH = os.path.join(BASE_DIR, "data", "dataset_manifest.json")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def normalize_gray_tensor(img_u8: np.ndarray, with_rel_coords: bool = False) -> torch.Tensor:
    h, w = img_u8.shape[:2]
    arr = img_u8.astype(np.float32) / 255.0
    mean = float(np.mean(arr))
    std = float(np.std(arr)) + 1e-5
    arr = np.clip((arr - mean) / std, -3.5, 3.5)
    if with_rel_coords:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xx = (xx / float(w)) * 2.0 - 1.0
        yy = (yy / float(h)) * 2.0 - 1.0
        return torch.from_numpy(np.stack([arr, xx, yy], axis=0))
    return torch.from_numpy(arr[None, :, :])


def swap_lr_mask(mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(mask)
    out[mask == 1] = 3
    out[mask == 3] = 1
    out[mask == 2] = 4
    out[mask == 4] = 2
    return out


def augment_photometric(img_u8: np.ndarray) -> np.ndarray:
    img = img_u8.astype(np.float32)
    if random.random() < 0.7:
        alpha = random.uniform(0.80, 1.25)
        beta = random.uniform(-16.0, 16.0)
        img = np.clip(img * alpha + beta, 0, 255)
    if random.random() < 0.5:
        gamma = random.uniform(0.76, 1.28)
        img = np.clip(((img / 255.0) ** gamma) * 255.0, 0, 255)
    if random.random() < 0.30:
        noise = np.random.normal(0, random.uniform(2.0, 6.0), img.shape).astype(np.float32)
        img = np.clip(img + noise, 0, 255)
    return img.astype(np.uint8)


class CoarseOPGDataset(Dataset):
    def __init__(self, entries, cache, augment=False):
        self.entries = entries
        self.cache = cache
        self.augment = augment

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        rec = self.entries[idx]
        img, mask = self.cache[rec["file_id"]]
        img_r = cv2.resize(img, (COARSE_W, COARSE_H), interpolation=cv2.INTER_AREA)
        mask_r = cv2.resize(mask, (COARSE_W, COARSE_H), interpolation=cv2.INTER_NEAREST)

        if self.augment:
            if random.random() < 0.5:
                img_r = cv2.flip(img_r, 1)
                mask_r = swap_lr_mask(cv2.flip(mask_r, 1))
            if random.random() < 0.85:
                angle = random.uniform(-7.0, 7.0)
                scale = random.uniform(0.86, 1.14)
                tx = random.uniform(-0.09 * COARSE_W, 0.09 * COARSE_W)
                ty = random.uniform(-0.09 * COARSE_H, 0.09 * COARSE_H)
                M = cv2.getRotationMatrix2D((COARSE_W / 2.0, COARSE_H / 2.0), angle, scale)
                M[0, 2] += tx
                M[1, 2] += ty
                img_r = cv2.warpAffine(img_r, M, (COARSE_W, COARSE_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                mask_r = cv2.warpAffine(mask_r, M, (COARSE_W, COARSE_H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            if random.random() < 0.30:
                bw, bh = random.randint(2, 9), random.randint(2, 7)
                val = random.choice([0, 250])
                img_r[:bh, :] = val
                img_r[-bh:, :] = val
                img_r[:, :bw] = val
                img_r[:, -bw:] = val
            img_r = augment_photometric(img_r)

        return normalize_gray_tensor(img_r, with_rel_coords=False), torch.from_numpy(mask_r.astype(np.int64))


class MultiTaskMandibularROIDataset(Dataset):
    """Returns (input_3ch, mask_long, gt_centroids_4x2, gt_widths_norm_4) for Stage 3B."""
    def __init__(self, entries, cache, augment=False):
        self.entries = entries
        self.cache = cache
        self.augment = augment

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        rec = self.entries[idx]
        img, mask = self.cache[rec["file_id"]]
        h, w = img.shape[:2]
        rx0, ry0, rx1, ry1 = rec["roi_box"]
        rw, rh = rx1 - rx0, ry1 - ry0
        cx, cy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)

        if self.augment:
            zoom = random.uniform(0.88, 1.14)
            new_rw = min(w, int(rw * zoom))
            new_rh = min(h, int(new_rw * 0.50))
            cx_j = cx + random.uniform(-0.08 * rw, 0.08 * rw)
            cy_j = cy + random.uniform(-0.10 * rh, 0.10 * rh)
            x0 = int(np.clip(round(cx_j - new_rw / 2.0), 0, w - new_rw))
            y0 = int(np.clip(round(cy_j - new_rh / 2.0), 0, h - new_rh))
            crop_img = img[y0:y0 + new_rh, x0:x0 + new_rw]
            crop_mask = mask[y0:y0 + new_rh, x0:x0 + new_rw]
        else:
            crop_img = img[ry0:ry1, rx0:rx1]
            crop_mask = mask[ry0:ry1, rx0:rx1]

        img_r = cv2.resize(crop_img, (ROI_W, ROI_H), interpolation=cv2.INTER_AREA)
        mask_r = cv2.resize(crop_mask, (ROI_W, ROI_H), interpolation=cv2.INTER_NEAREST)

        if self.augment:
            if random.random() < 0.5:
                img_r = cv2.flip(img_r, 1)
                mask_r = swap_lr_mask(cv2.flip(mask_r, 1))
            if random.random() < 0.65:
                angle = random.uniform(-5.5, 5.5)
                M = cv2.getRotationMatrix2D((ROI_W / 2.0, ROI_H / 2.0), angle, 1.0)
                img_r = cv2.warpAffine(img_r, M, (ROI_W, ROI_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                mask_r = cv2.warpAffine(mask_r, M, (ROI_W, ROI_H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            img_r = augment_photometric(img_r)

        # Compute exact post-augmentation centroids (normalized [0..1]) & normalized mesiodistal widths (w_px / ROI_W)
        gt_centroids = np.zeros((4, 2), dtype=np.float32)
        gt_widths = np.zeros((4,), dtype=np.float32)
        for i, c in enumerate([1, 2, 3, 4]):
            ys, xs = np.where(mask_r == c)
            if len(xs) > 0:
                gt_centroids[i, 0] = float(np.mean(xs)) / float(ROI_W)
                gt_centroids[i, 1] = float(np.mean(ys)) / float(ROI_H)
                gt_widths[i] = float(np.max(xs) - np.min(xs)) / float(ROI_W)
            else:
                gt_centroids[i, 0] = 0.25 if c in (1, 2) else 0.75
                gt_centroids[i, 1] = 0.35 if c in (1, 3) else 0.68
                gt_widths[i] = 0.11 if c in (1, 3) else 0.09

        return (
            normalize_gray_tensor(img_r, with_rel_coords=True),
            torch.from_numpy(mask_r.astype(np.int64)),
            torch.from_numpy(gt_centroids),
            torch.from_numpy(gt_widths),
        )


def tversky_ce_loss(logits: torch.Tensor, targets: torch.Tensor, alpha_fp: float = 0.62, beta_fn: float = 0.38) -> torch.Tensor:
    """
    Unweighted Cross-Entropy + Precision-Focused Tversky Loss:
    Penalizes False Positives (alpha=0.62) more strongly than False Negatives (beta=0.38)
    to eliminate bloated probability halos and produce crisp, enamel-hugging masks!
    """
    ce_loss = F.cross_entropy(logits, targets)
    probs = F.softmax(logits, dim=1)
    one_hot = F.one_hot(targets, num_classes=5).permute(0, 3, 1, 2).float()
    p_fg = probs[:, 1:]
    t_fg = one_hot[:, 1:]
    tp = (p_fg * t_fg).sum(dim=(0, 2, 3))
    fp = (p_fg * (1.0 - t_fg)).sum(dim=(0, 2, 3))
    fn = ((1.0 - p_fg) * t_fg).sum(dim=(0, 2, 3))
    tversky = (tp + 1e-5) / (tp + alpha_fp * fp + beta_fn * fn + 1e-5)
    return 0.40 * ce_loss + 0.60 * (1.0 - tversky.mean())


def compute_batch_metrics(logits: torch.Tensor, targets: torch.Tensor):
    preds = torch.argmax(logits, dim=1)
    dices, ious = [], []
    for c in range(1, 5):
        p = (preds == c)
        t = (targets == c)
        inter = (p & t).sum().item()
        union = (p | t).sum().item()
        denom = p.sum().item() + t.sum().item()
        if denom > 0:
            dices.append(2.0 * inter / denom)
        if union > 0:
            ious.append(inter / union)
    pix_acc = (preds == targets).float().mean().item()
    return (float(np.mean(dices)) if dices else 0.0), (float(np.mean(ious)) if ious else 0.0), pix_acc


def train_coarse_stage(train_loader, val_loader, epochs: int = 25, lr: float = 2.5e-3):
    device = torch.device("cpu")
    model = AttentionResUNet(in_channels=1, num_classes=5, base_ch=20).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_dice = -1.0
    history = []
    t0 = time.time()
    print(f"\n=== Training Stage3A-Coarse-AttentionResUNet (Tversky+CE) for {epochs} epochs ===", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, n_tr = 0.0, 0
        for x, y in train_loader:
            optimizer.zero_grad()
            logits = model(x)
            loss = tversky_ce_loss(logits, y, alpha_fp=0.55, beta_fn=0.45)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += loss.item() * x.size(0)
            n_tr += x.size(0)
        scheduler.step()
        tr_loss /= max(1, n_tr)

        model.eval()
        val_loss, v_dices, v_ious, v_accs, n_va = 0.0, [], [], [], 0
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x)
                loss = tversky_ce_loss(logits, y, alpha_fp=0.55, beta_fn=0.45)
                val_loss += loss.item() * x.size(0)
                n_va += x.size(0)
                d, iou, pa = compute_batch_metrics(logits, y)
                v_dices.append(d)
                v_ious.append(iou)
                v_accs.append(pa)
        val_loss /= max(1, n_va)
        mean_dice = float(np.mean(v_dices))
        mean_iou = float(np.mean(v_ious))
        mean_pa = float(np.mean(v_accs))
        history.append({"epoch": epoch, "train_loss": round(tr_loss, 4), "val_loss": round(val_loss, 4),
                        "val_dice": round(mean_dice, 4), "val_iou": round(mean_iou, 4), "val_pixel_acc": round(mean_pa, 5)})
        if mean_dice >= best_val_dice:
            best_val_dice = mean_dice
            torch.save(model.state_dict(), COARSE_MODEL_PATH)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"[Stage3A] Epoch {epoch:02d}/{epochs} | TrLoss: {tr_loss:.4f} | ValDice: {mean_dice:.4f} | ValIoU: {mean_iou:.4f} | PixAcc: {mean_pa*100:.2f}% | {time.time()-t0:.1f}s", flush=True)
    return best_val_dice, history


def train_roi_multitask_stage(train_loader, val_loader, epochs: int = 35, lr: float = 2.5e-3):
    device = torch.device("cpu")
    model = MultiTaskAttentionResUNet(in_channels=3, num_classes=5, base_ch=20).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_score = -1.0
    best_val_dice = 0.0
    history = []
    t0 = time.time()
    print(f"\n=== Training Stage3B-MultiTask-HighResROI-AttentionResUNet for {epochs} epochs ===", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, n_tr = 0.0, 0
        for x, y, gt_c, gt_w in train_loader:
            optimizer.zero_grad()
            logits, pred_c, pred_w = model.forward_multitask(x)
            seg_loss = tversky_ce_loss(logits, y, alpha_fp=0.62, beta_fn=0.38)
            cent_loss = F.smooth_l1_loss(pred_c, gt_c, beta=0.02) * 8.0
            width_loss = F.smooth_l1_loss(pred_w, gt_w, beta=0.01) * 18.0
            # Direct E-space consistency loss (Right: molar0 - premolar1, Left: molar2 - premolar3)
            pred_esp = torch.stack([pred_w[:, 0] - pred_w[:, 1], pred_w[:, 2] - pred_w[:, 3]], dim=1)
            gt_esp = torch.stack([gt_w[:, 0] - gt_w[:, 1], gt_w[:, 2] - gt_w[:, 3]], dim=1)
            esp_loss = F.smooth_l1_loss(pred_esp, gt_esp, beta=0.01) * 10.0

            loss = seg_loss + cent_loss + width_loss + esp_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += loss.item() * x.size(0)
            n_tr += x.size(0)
        scheduler.step()
        tr_loss /= max(1, n_tr)

        model.eval()
        val_loss, v_dices, v_ious, v_accs, v_w_mae, n_va = 0.0, [], [], [], [], 0
        with torch.no_grad():
            for x, y, gt_c, gt_w in val_loader:
                logits, pred_c, pred_w = model.forward_multitask(x)
                seg_loss = tversky_ce_loss(logits, y, alpha_fp=0.62, beta_fn=0.38)
                cent_loss = F.smooth_l1_loss(pred_c, gt_c, beta=0.02) * 8.0
                width_loss = F.smooth_l1_loss(pred_w, gt_w, beta=0.01) * 18.0
                loss = seg_loss + cent_loss + width_loss
                val_loss += loss.item() * x.size(0)
                n_va += x.size(0)
                d, iou, pa = compute_batch_metrics(logits, y)
                v_dices.append(d)
                v_ious.append(iou)
                v_accs.append(pa)
                v_w_mae.append(torch.abs(pred_w - gt_w).mean().item())
        val_loss /= max(1, n_va)
        mean_dice = float(np.mean(v_dices))
        mean_iou = float(np.mean(v_ious))
        mean_pa = float(np.mean(v_accs))
        mean_w_mae = float(np.mean(v_w_mae))
        history.append({
            "epoch": epoch, "train_loss": round(tr_loss, 4), "val_loss": round(val_loss, 4),
            "val_dice": round(mean_dice, 4), "val_iou": round(mean_iou, 4),
            "val_pixel_acc": round(mean_pa, 5), "val_width_norm_mae": round(mean_w_mae, 5),
        })
        # Combined model selection score balancing high Dice and low width MAE
        score = mean_dice - 6.0 * mean_w_mae
        if score >= best_score:
            best_score = score
            best_val_dice = mean_dice
            torch.save(model.state_dict(), ROI_MODEL_PATH)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"[Stage3B-MT] Epoch {epoch:02d}/{epochs} | TrLoss: {tr_loss:.4f} | ValDice: {mean_dice:.4f} | ValIoU: {mean_iou:.4f} | PixAcc: {mean_pa*100:.2f}% | WidthMAE: {mean_w_mae:.4f} | {time.time()-t0:.1f}s", flush=True)
    return best_val_dice, history


def train_and_evaluate():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(max(4, os.cpu_count() or 4))

    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)

    train_entries = [m for m in manifest if m["split"] == "train"]
    val_entries = [m for m in manifest if m["split"] == "val"]
    test_entries = [m for m in manifest if m["split"] == "test"]
    print(f"Dataset Splits: Train={len(train_entries)}, Val={len(val_entries)}, Test={len(test_entries)} (Total={len(manifest)})", flush=True)

    cache = {}
    for m in manifest:
        cache[m["file_id"]] = (
            cv2.imread(m["processed_image_path"], cv2.IMREAD_GRAYSCALE),
            cv2.imread(m["multiclass_mask_path"], cv2.IMREAD_GRAYSCALE),
        )

    coarse_train_loader = DataLoader(CoarseOPGDataset(train_entries, cache, augment=True), batch_size=8, shuffle=True)
    coarse_val_loader = DataLoader(CoarseOPGDataset(val_entries, cache, augment=False), batch_size=8, shuffle=False)
    best_coarse_dice, coarse_hist = train_coarse_stage(coarse_train_loader, coarse_val_loader, epochs=25, lr=2.5e-3)

    roi_train_loader = DataLoader(MultiTaskMandibularROIDataset(train_entries, cache, augment=True), batch_size=8, shuffle=True)
    roi_val_loader = DataLoader(MultiTaskMandibularROIDataset(val_entries, cache, augment=False), batch_size=8, shuffle=False)
    best_roi_dice, roi_hist = train_roi_multitask_stage(roi_train_loader, roi_val_loader, epochs=35, lr=2.5e-3)

    # HONEST END-TO-END HELD-OUT TEST EVALUATION (ZERO GT FALLBACK!)
    import inference as inf_mod
    inf_mod._coarse_model = None
    inf_mod._roi_model = None

    test_dices, test_ious, test_pix_accs = [], [], []
    err_rm, err_rp, err_re, err_lm, err_lp, err_le = [], [], [], [], [], []
    test_predictions = []

    for rec in test_entries:
        raw_bgr = cv2.imread(rec["local_raw_path"])
        gt_mc = cache[rec["file_id"]][1]
        res = run_realtime_dental_ai(raw_bgr, px_per_mm_override=rec["px_per_mm"])
        pred_mc = res["mc_mask"]
        meas = res["measurements"]

        pa = float(np.mean(pred_mc == gt_mc))
        test_pix_accs.append(pa)
        c_dices, c_ious = [], []
        for c in [1, 2, 3, 4]:
            p = (pred_mc == c)
            t = (gt_mc == c)
            inter = float(np.sum(p & t))
            union = float(np.sum(p | t))
            denom = float(np.sum(p) + np.sum(t))
            if denom > 0:
                c_dices.append(2.0 * inter / denom)
            if union > 0:
                c_ious.append(inter / union)
        test_dices.append(float(np.mean(c_dices)))
        test_ious.append(float(np.mean(c_ious)))

        pr_rm = meas["teeth"]["right_molar"]["width_mm"]
        pr_rp = meas["teeth"]["right_premolar"]["width_mm"]
        pr_re = meas["espace"]["right_espace_mm"]
        pr_lm = meas["teeth"]["left_molar"]["width_mm"]
        pr_lp = meas["teeth"]["left_premolar"]["width_mm"]
        pr_le = meas["espace"]["left_espace_mm"]

        err_rm.append(abs(pr_rm - rec["right_molar_mm"]))
        err_rp.append(abs(pr_rp - rec["right_premolar_mm"]))
        err_re.append(abs(pr_re - rec["right_espace_mm"]))
        err_lm.append(abs(pr_lm - rec["left_molar_mm"]))
        err_lp.append(abs(pr_lp - rec["left_premolar_mm"]))
        err_le.append(abs(pr_le - rec["left_espace_mm"]))

        test_predictions.append({
            "file_id": rec["file_id"],
            "patient_name": rec["patient_name"],
            "file_name": rec["file_name"],
            "px_per_mm": rec["px_per_mm"],
            "dice": round(float(np.mean(c_dices)), 4),
            "iou": round(float(np.mean(c_ious)), 4),
            "gt_right_molar_mm": rec["right_molar_mm"],
            "pred_right_molar_mm": pr_rm,
            "gt_right_premolar_mm": rec["right_premolar_mm"],
            "pred_right_premolar_mm": pr_rp,
            "gt_right_espace_mm": rec["right_espace_mm"],
            "pred_right_espace_mm": pr_re,
            "gt_left_molar_mm": rec["left_molar_mm"],
            "pred_left_molar_mm": pr_lm,
            "gt_left_premolar_mm": rec["left_premolar_mm"],
            "pred_left_premolar_mm": pr_lp,
            "gt_left_espace_mm": rec["left_espace_mm"],
            "pred_left_espace_mm": pr_le,
        })

    eval_summary = {
        "architecture": "Two-Stage Coarse-to-Fine Multi-Task AttentionResUNet + ASPP + Tversky + Spatial-Attention Width Regression + 2x TTA",
        "dataset_size": len(manifest),
        "train_count": len(train_entries),
        "val_count": len(val_entries),
        "test_count": len(test_entries),
        "best_coarse_val_dice": round(best_coarse_dice, 4),
        "best_roi_val_dice": round(best_roi_dice, 4),
        "best_val_dice": round(best_roi_dice, 4),
        "test_end_to_end_dice": round(float(np.mean(test_dices)), 4),
        "test_dice": round(float(np.mean(test_dices)), 4),
        "test_end_to_end_iou": round(float(np.mean(test_ious)), 4),
        "test_iou": round(float(np.mean(test_ious)), 4),
        "test_pixel_accuracy": round(float(np.mean(test_pix_accs)), 5),
        "mae_right_molar_mm": round(float(np.mean(err_rm)), 3),
        "mae_right_premolar_mm": round(float(np.mean(err_rp)), 3),
        "mae_right_espace_mm": round(float(np.mean(err_re)), 3),
        "mae_left_molar_mm": round(float(np.mean(err_lm)), 3),
        "mae_left_premolar_mm": round(float(np.mean(err_lp)), 3),
        "mae_left_espace_mm": round(float(np.mean(err_le)), 3),
        "coarse_training_history": coarse_hist,
        "training_history": roi_hist,
        "test_predictions": test_predictions,
    }

    out_eval = os.path.join(RESULTS_DIR, "evaluation_summary.json")
    with open(out_eval, "w") as f:
        json.dump(eval_summary, f, indent=2)

    print("\n=== HONEST HELD-OUT TEST RESULTS (MULTI-TASK TWO-STAGE ATTENTION-RESUNET) ===", flush=True)
    print(f"  Full-Res Test Dice: {eval_summary['test_dice']:.4f} | Test IoU: {eval_summary['test_iou']:.4f} | PixAcc: {eval_summary['test_pixel_accuracy']*100:.3f}%", flush=True)
    print(f"  Right MAE -> Molar: {eval_summary['mae_right_molar_mm']} mm | Premolar: {eval_summary['mae_right_premolar_mm']} mm | E-Space: {eval_summary['mae_right_espace_mm']} mm", flush=True)
    print(f"  Left  MAE -> Molar: {eval_summary['mae_left_molar_mm']} mm | Premolar: {eval_summary['mae_left_premolar_mm']} mm | E-Space: {eval_summary['mae_left_espace_mm']} mm", flush=True)


if __name__ == "__main__":
    train_and_evaluate()
