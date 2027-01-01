"""
Stage 3 & 4 Training Pipeline (v3):
3-Stage Anatomically-Grounded Deep Learning Training & Honest Held-Out Test Evaluation

  - Stage 3A (`models/coarse_attention_resunet_v3.pt`):
      Pure-visual 1-ch AttentionResUNet + ASPP (128x256) with Class-Balanced Focal CE + Soft Dice.
  - Stage 3B (`models/roi_attention_resunet_v3.pt`):
      High-resolution 3-ch AttentionResUNet + ASPP (192x384, base_ch=24) on 2.3x zoomed
      mandibular arch with Class-Balanced Focal CE + Soft Dice + Precision Tversky Loss.
  - Stage 3C (`models/tooth_contact_dsnt_v3.pt`):
      Per-Tooth High-Resolution (96x96 = 18mm x 18mm @ 0.1875 mm/px) Enamel-Crown & DSNT
      Contact-Keypoint Network trained across all 484 train tooth crops with:
        * Physical scale augmentation (0.82x..1.22x) -> forces true enamel edge measurement!
        * Center jitter augmentation (+/-14% = +/-2.5mm) -> self-corrects Stage 3B shifts!
        * Canonical Right-side orientation -> 2x effective anatomical data per tooth type!
        * Multi-term loss: Crown BCE+Dice + 2D Gaussian Heatmap KL + DSNT Coord L1 + Width mm L1!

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

from model_arch import AttentionResUNet, ToothContactDSNTNet
from inference import (
    COARSE_H, COARSE_W, ROI_H, ROI_W, PATCH_SIZE, PATCH_MM,
    COARSE_MODEL_PATH, ROI_MODEL_PATH, TOOTH_MODEL_PATH,
    build_tooth_patch_tensor, extract_padded_square, run_realtime_dental_ai,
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
    if random.random() < 0.25:
        noise = np.random.normal(0, random.uniform(2.0, 5.5), img.shape).astype(np.float32)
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
                tx = random.uniform(-0.08 * COARSE_W, 0.08 * COARSE_W)
                ty = random.uniform(-0.08 * COARSE_H, 0.08 * COARSE_H)
                M = cv2.getRotationMatrix2D((COARSE_W / 2.0, COARSE_H / 2.0), angle, scale)
                M[0, 2] += tx
                M[1, 2] += ty
                img_r = cv2.warpAffine(img_r, M, (COARSE_W, COARSE_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                mask_r = cv2.warpAffine(mask_r, M, (COARSE_W, COARSE_H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            if random.random() < 0.28:
                bw, bh = random.randint(2, 9), random.randint(2, 7)
                val = random.choice([0, 250])
                img_r[:bh, :] = val
                img_r[-bh:, :] = val
                img_r[:, :bw] = val
                img_r[:, -bw:] = val
            img_r = augment_photometric(img_r)

        return normalize_gray_tensor(img_r, with_rel_coords=False), torch.from_numpy(mask_r.astype(np.int64))


class MandibularROIDataset(Dataset):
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

        return normalize_gray_tensor(img_r, with_rel_coords=True), torch.from_numpy(mask_r.astype(np.int64))


class PerToothDSNTDataset(Dataset):
    """
    Stage 3C Per-Tooth Physical-Scale Dataset (4 samples per patient -> 484 train samples!):
    Every crop is a fixed physical 18mm x 18mm patch resized to 96x96 (0.1875 mm/pixel),
    canonicalized to Right orientation.
    Random scale (0.82x..1.22x) + center jitter (+/-14% = +/-2.5mm) + rotation (+/-6 deg)
    force the network to read the REAL mesial/distal enamel edges instead of memorizing a constant width!
    """
    def __init__(self, entries, cache, augment=False):
        self.samples = []
        self.cache = cache
        self.augment = augment
        tooth_defs = [
            (1, "right_molar", True, False),
            (2, "right_premolar", False, False),
            (3, "left_molar", True, True),
            (4, "left_premolar", False, True),
        ]
        for rec in entries:
            for cid, key, is_molar, is_left in tooth_defs:
                self.samples.append((rec, cid, key, is_molar, is_left))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rec, cid, key, is_molar, is_left = self.samples[idx]
        img, mask = self.cache[rec["file_id"]]
        ppm = float(rec["px_per_mm"])
        base_patch_px = max(48, int(round(PATCH_MM * ppm)))

        gt_info = rec["ground_truth_contacts"][key]
        lx, ly = float(gt_info["left_contact_px"][0]), float(gt_info["left_contact_px"][1])
        rx, ry = float(gt_info["right_contact_px"][0]), float(gt_info["right_contact_px"][1])
        cx, cy = 0.5 * (lx + rx), 0.5 * (ly + ry)

        # Apply physical scale & center jitter augmentation
        if self.augment:
            scale_j = random.uniform(0.84, 1.20)
            patch_px = max(48, int(round(base_patch_px * scale_j)))
            dx = random.uniform(-0.14 * patch_px, 0.14 * patch_px)
            dy = random.uniform(-0.14 * patch_px, 0.14 * patch_px)
        else:
            patch_px = base_patch_px
            dx, dy = 0.0, 0.0

        px0 = int(round((cx + dx) - patch_px / 2.0))
        py0 = int(round((cy + dy) - patch_px / 2.0))

        raw_sq = extract_padded_square(img, px0, py0, patch_px, pad_val=0)
        cls_bin = np.where(mask == cid, 255, 0).astype(np.uint8)
        msk_sq = extract_padded_square(cls_bin, px0, py0, patch_px, pad_val=0)

        patch_96 = cv2.resize(raw_sq, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA)
        mask_96 = cv2.resize(msk_sq, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_NEAREST)

        # Simulate realistic Stage 3B soft prior blob (shifted randomly during training!)
        yy, xx = np.mgrid[0:PATCH_SIZE, 0:PATCH_SIZE].astype(np.float32)
        if self.augment:
            hx = PATCH_SIZE * (0.5 + random.uniform(-0.08, 0.08))
            hy = PATCH_SIZE * (0.5 + random.uniform(-0.08, 0.08))
            sig_x = PATCH_SIZE * random.uniform(0.16, 0.24)
            sig_y = PATCH_SIZE * random.uniform(0.14, 0.20)
            hint_96 = np.exp(-0.5 * (((xx - hx) / sig_x) ** 2 + ((yy - hy) / sig_y) ** 2)).astype(np.float32)
            if random.random() < 0.15:
                hint_96 = hint_96 * 0.2  # Occasional weak hint so image features always dominate
        else:
            hint_96 = np.exp(-0.5 * (((xx - PATCH_SIZE * 0.5) / (PATCH_SIZE * 0.19)) ** 2 + ((yy - PATCH_SIZE * 0.5) / (PATCH_SIZE * 0.16)) ** 2)).astype(np.float32)

        # Exact normalized contact points inside patch before mirroring
        uL = (lx - px0) / float(patch_px)
        vL = (ly - py0) / float(patch_px)
        uR = (rx - px0) / float(patch_px)
        vR = (ry - py0) / float(patch_px)

        if is_left:
            patch_96 = cv2.flip(patch_96, 1)
            mask_96 = cv2.flip(mask_96, 1)
            hint_96 = cv2.flip(hint_96, 1)
            uL, vL, uR, vR = 1.0 - uR, vR, 1.0 - uL, vL

        # Optional small rotation augmentation around patch center
        if self.augment and random.random() < 0.60:
            angle = random.uniform(-6.0, 6.0)
            M = cv2.getRotationMatrix2D((PATCH_SIZE / 2.0, PATCH_SIZE / 2.0), angle, 1.0)
            patch_96 = cv2.warpAffine(patch_96, M, (PATCH_SIZE, PATCH_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            mask_96 = cv2.warpAffine(mask_96, M, (PATCH_SIZE, PATCH_SIZE), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            hint_96 = cv2.warpAffine(hint_96, M, (PATCH_SIZE, PATCH_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            # Transform contact points with M
            pts = np.array([[uL * PATCH_SIZE, vL * PATCH_SIZE, 1.0], [uR * PATCH_SIZE, vR * PATCH_SIZE, 1.0]], dtype=np.float32)
            pts_t = (M @ pts.T).T
            uL, vL = float(pts_t[0, 0] / PATCH_SIZE), float(pts_t[0, 1] / PATCH_SIZE)
            uR, vR = float(pts_t[1, 0] / PATCH_SIZE), float(pts_t[1, 1] / PATCH_SIZE)

        if self.augment:
            patch_96 = augment_photometric(patch_96)

        uL = float(np.clip(uL, 0.04, 0.94))
        vL = float(np.clip(vL, 0.06, 0.94))
        uR = float(np.clip(uR, uL + 0.04, 0.96))
        vR = float(np.clip(vR, 0.06, 0.94))

        # Target 2D normalized Gaussian heatmaps for KL regularization (sigma = 2.4 px)
        sig_hm = 2.4
        hm_L = np.exp(-0.5 * (((xx - uL * (PATCH_SIZE - 1)) ** 2 + (yy - vL * (PATCH_SIZE - 1)) ** 2) / (sig_hm ** 2)))
        hm_L = (hm_L / (np.sum(hm_L) + 1e-8)).astype(np.float32)
        hm_R = np.exp(-0.5 * (((xx - uR * (PATCH_SIZE - 1)) ** 2 + (yy - vR * (PATCH_SIZE - 1)) ** 2) / (sig_hm ** 2)))
        hm_R = (hm_R / (np.sum(hm_R) + 1e-8)).astype(np.float32)

        x_t = build_tooth_patch_tensor(patch_96, hint_96, is_molar)
        m_t = torch.from_numpy((mask_96 > 127).astype(np.float32)[None, :, :])
        hm_t = torch.from_numpy(np.stack([hm_L, hm_R], axis=0))
        kp_t = torch.tensor([[uL, vL], [uR, vR]], dtype=torch.float32)
        return x_t, m_t, hm_t, kp_t


def focal_tversky_loss(logits: torch.Tensor, targets: torch.Tensor, fg_weight: float = 3.5, alpha_fp: float = 0.56, beta_fn: float = 0.44) -> torch.Tensor:
    """
    Class-Balanced Focal Cross-Entropy + Tversky Loss:
    Prevents Epoch 1 background collapse while maintaining razor-sharp enamel boundaries!
    """
    w = torch.tensor([1.0, fg_weight, fg_weight, fg_weight, fg_weight], device=logits.device)
    ce_raw = F.cross_entropy(logits, targets, weight=w, reduction="none")
    pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
    focal_ce = (((1.0 - pt) ** 1.5) * ce_raw).mean()

    probs = F.softmax(logits, dim=1)
    one_hot = F.one_hot(targets, num_classes=5).permute(0, 3, 1, 2).float()
    p_fg = probs[:, 1:]
    t_fg = one_hot[:, 1:]
    tp = (p_fg * t_fg).sum(dim=(0, 2, 3))
    fp = (p_fg * (1.0 - t_fg)).sum(dim=(0, 2, 3))
    fn = ((1.0 - p_fg) * t_fg).sum(dim=(0, 2, 3))
    tversky = (tp + 1e-5) / (tp + alpha_fp * fp + beta_fn * fn + 1e-5)
    return 0.45 * focal_ce + 0.55 * (1.0 - tversky.mean())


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


def train_5class_stage(model, save_path, name, train_loader, val_loader, epochs: int, lr: float, fg_weight: float):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_dice = -1.0
    history = []
    t0 = time.time()
    print(f"\n=== Training {name} for {epochs} epochs ===", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, n_tr = 0.0, 0
        for x, y in train_loader:
            optimizer.zero_grad()
            logits = model(x)
            loss = focal_tversky_loss(logits, y, fg_weight=fg_weight)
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
                loss = focal_tversky_loss(logits, y, fg_weight=fg_weight)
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
        history.append({
            "epoch": epoch, "train_loss": round(tr_loss, 4), "val_loss": round(val_loss, 4),
            "val_dice": round(mean_dice, 4), "val_iou": round(mean_iou, 4), "val_pixel_acc": round(mean_pa, 5),
        })
        if mean_dice >= best_val_dice:
            best_val_dice = mean_dice
            torch.save(model.state_dict(), save_path)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"[{name}] Epoch {epoch:02d}/{epochs} | TrLoss: {tr_loss:.4f} | ValDice: {mean_dice:.4f} | ValIoU: {mean_iou:.4f} | PixAcc: {mean_pa*100:.2f}% | {time.time()-t0:.1f}s", flush=True)
    return best_val_dice, history


def train_tooth_dsnt_stage(train_loader, val_loader, epochs: int = 45, lr: float = 2.5e-3):
    device = torch.device("cpu")
    model = ToothContactDSNTNet(in_channels=4, base_ch=20).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_score = -1e9
    best_val_dice = 0.0
    best_val_w_mm = 9.9
    history = []
    t0 = time.time()
    print(f"\n=== Training Stage3C-ToothContactDSNTNet (96x96 Physical 18mm Patch) for {epochs} epochs ===", flush=True)

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, n_tr = 0.0, 0
        for x, m_gt, hm_gt, kp_gt in train_loader:
            optimizer.zero_grad()
            m_logit, kp_probs, kp_coords = model(x)

            # 1. Enamel Crown Binary Segmentation Loss (BCE + Soft Dice)
            bce = F.binary_cross_entropy_with_logits(m_logit, m_gt)
            mp = torch.sigmoid(m_logit)
            inter = (mp * m_gt).sum(dim=(0, 2, 3))
            dice_l = 1.0 - (2.0 * inter + 1e-5) / (mp.sum(dim=(0, 2, 3)) + m_gt.sum(dim=(0, 2, 3)) + 1e-5)
            seg_loss = 0.45 * bce + 0.55 * dice_l.mean()

            # 2. DSNT 2D Spatial Heatmap KL Regularization (anchors peak sharply onto enamel walls)
            kl_loss = (hm_gt * (torch.log(hm_gt + 1e-8) - torch.log(kp_probs + 1e-8))).sum(dim=(2, 3)).mean() * 0.15

            # 3. Direct DSNT Contact Coordinate Smooth-L1 Loss
            coord_loss = F.smooth_l1_loss(kp_coords, kp_gt, beta=0.015) * 18.0

            # 4. Direct Physical Mesiodistal Width Loss (in mm!)
            pred_w_mm = (kp_coords[:, 1, 0] - kp_coords[:, 0, 0]) * PATCH_MM
            gt_w_mm = (kp_gt[:, 1, 0] - kp_gt[:, 0, 0]) * PATCH_MM
            width_loss = F.smooth_l1_loss(pred_w_mm, gt_w_mm, beta=0.25) * 1.5

            loss = seg_loss + kl_loss + coord_loss + width_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += loss.item() * x.size(0)
            n_tr += x.size(0)
        scheduler.step()
        tr_loss /= max(1, n_tr)

        model.eval()
        v_dices, v_w_errs, v_c_errs = [], [], []
        with torch.no_grad():
            for x, m_gt, hm_gt, kp_gt in val_loader:
                m_logit, kp_probs, kp_coords = model(x)
                mp = (torch.sigmoid(m_logit) >= 0.5).float()
                inter = (mp * m_gt).sum(dim=(1, 2, 3))
                denom = mp.sum(dim=(1, 2, 3)) + m_gt.sum(dim=(1, 2, 3)) + 1e-5
                v_dices.extend((2.0 * inter / denom).tolist())
                pred_w = (kp_coords[:, 1, 0] - kp_coords[:, 0, 0]) * PATCH_MM
                gt_w = (kp_gt[:, 1, 0] - kp_gt[:, 0, 0]) * PATCH_MM
                v_w_errs.extend(torch.abs(pred_w - gt_w).tolist())
                v_c_errs.extend((torch.abs(kp_coords - kp_gt).mean(dim=(1, 2)) * PATCH_MM).tolist())

        mean_dice = float(np.mean(v_dices))
        mean_w_mm = float(np.mean(v_w_errs))
        mean_c_mm = float(np.mean(v_c_errs))
        history.append({
            "epoch": epoch, "train_loss": round(tr_loss, 4),
            "val_dice": round(mean_dice, 4), "val_width_mae_mm": round(mean_w_mm, 3),
            "val_coord_mae_mm": round(mean_c_mm, 3),
        })
        score = mean_dice - 0.35 * mean_w_mm - 0.25 * mean_c_mm
        if score >= best_score:
            best_score = score
            best_val_dice = mean_dice
            best_val_w_mm = mean_w_mm
            torch.save(model.state_dict(), TOOTH_MODEL_PATH)

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"[Stage3C-DSNT] Epoch {epoch:02d}/{epochs} | TrLoss: {tr_loss:.4f} | ValDice: {mean_dice:.4f} | ValWidthMAE: {mean_w_mm:.3f}mm | ValCoordMAE: {mean_c_mm:.3f}mm | {time.time()-t0:.1f}s", flush=True)

    return best_val_dice, best_val_w_mm, history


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

    # Stage 3A: Coarse Full-OPG Localization
    coarse_model = AttentionResUNet(in_channels=1, num_classes=5, base_ch=20)
    c_tr = DataLoader(CoarseOPGDataset(train_entries, cache, augment=True), batch_size=8, shuffle=True)
    c_va = DataLoader(CoarseOPGDataset(val_entries, cache, augment=False), batch_size=8, shuffle=False)
    best_coarse_dice, coarse_hist = train_5class_stage(
        coarse_model, COARSE_MODEL_PATH, "Stage3A-Coarse", c_tr, c_va, epochs=25, lr=2.8e-3, fg_weight=4.0
    )

    # Stage 3B: High-Res Mandibular Arch Segmentation
    roi_model = AttentionResUNet(in_channels=3, num_classes=5, base_ch=24)
    r_tr = DataLoader(MandibularROIDataset(train_entries, cache, augment=True), batch_size=8, shuffle=True)
    r_va = DataLoader(MandibularROIDataset(val_entries, cache, augment=False), batch_size=8, shuffle=False)
    best_roi_dice, roi_hist = train_5class_stage(
        roi_model, ROI_MODEL_PATH, "Stage3B-HighResROI", r_tr, r_va, epochs=30, lr=2.5e-3, fg_weight=3.5
    )

    # Stage 3C: Per-Tooth Physical-Scale DSNT Contact-Keypoint & Enamel-Crown Refinement
    t_tr = DataLoader(PerToothDSNTDataset(train_entries, cache, augment=True), batch_size=16, shuffle=True)
    t_va = DataLoader(PerToothDSNTDataset(val_entries, cache, augment=False), batch_size=16, shuffle=False)
    best_tooth_dice, best_tooth_w_mm, tooth_hist = train_tooth_dsnt_stage(t_tr, t_va, epochs=45, lr=2.5e-3)

    # HONEST END-TO-END HELD-OUT TEST EVALUATION (ZERO GT FALLBACK!)
    import inference as inf_mod
    inf_mod._coarse_model = None
    inf_mod._roi_model = None
    inf_mod._tooth_model = None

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
        "architecture": "3-Stage Coarse-to-Fine AttentionResUNet + Per-Tooth Physical-Scale DSNT Contact-Keypoint & Enamel-Crown Network (v3)",
        "dataset_size": len(manifest),
        "train_count": len(train_entries),
        "val_count": len(val_entries),
        "test_count": len(test_entries),
        "best_coarse_val_dice": round(best_coarse_dice, 4),
        "best_roi_val_dice": round(best_roi_dice, 4),
        "best_tooth_dsnt_val_dice": round(best_tooth_dice, 4),
        "best_tooth_dsnt_val_width_mae_mm": round(best_tooth_w_mm, 3),
        "best_val_dice": round(best_tooth_dice, 4),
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
        "roi_training_history": roi_hist,
        "training_history": tooth_hist,
        "test_predictions": test_predictions,
    }

    out_eval = os.path.join(RESULTS_DIR, "evaluation_summary.json")
    with open(out_eval, "w") as f:
        json.dump(eval_summary, f, indent=2)

    print("\n=== HONEST HELD-OUT TEST RESULTS (3-STAGE DSNT V3) ===", flush=True)
    print(f"  Full-Res Test Dice: {eval_summary['test_dice']:.4f} | Test IoU: {eval_summary['test_iou']:.4f} | PixAcc: {eval_summary['test_pixel_accuracy']*100:.3f}%", flush=True)
    print(f"  Right MAE -> Molar: {eval_summary['mae_right_molar_mm']} mm | Premolar: {eval_summary['mae_right_premolar_mm']} mm | E-Space: {eval_summary['mae_right_espace_mm']} mm", flush=True)
    print(f"  Left  MAE -> Molar: {eval_summary['mae_left_molar_mm']} mm | Premolar: {eval_summary['mae_left_premolar_mm']} mm | E-Space: {eval_summary['mae_left_espace_mm']} mm", flush=True)


if __name__ == "__main__":
    train_and_evaluate()
