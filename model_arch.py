"""
Deep Learning Architecture for Real-Time Dental Panoramic Tooth Segmentation:
Two-Stage Coarse-to-Fine Attention Residual U-Net (AttentionResUNet) with
Atrous Spatial Pyramid Pooling (ASPP) bottleneck and Attention Gates on skip connections.

Key Design Improvements over Vanilla U-Net:
1. Residual Double-Conv Blocks (ResConvBlock) with GroupNorm + SiLU for stable convergence on small/medium medical datasets.
2. Attention Gates (Oktay et al.) on every decoder skip connection to suppress background bone/borders and focus strictly on tooth crowns.
3. ASPP Multi-Scale Dilated Bottleneck (dilations 1, 2, 4) so the model perceives full mandibular arch context (1st molar, 2nd primary molar, 1st primary molar, underlying 2nd premolar crypt).
4. Pure visual image features (no CoordConv shortcut) so the model generalizes reliably to unseen raw OPGs with arbitrary framing, borders, magnification, or head tilt.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        g1 = 8 if out_ch % 8 == 0 else (4 if out_ch % 4 == 0 else 1)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(g1, out_ch)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(g1, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        out = self.act(self.norm1(self.conv1(x)))
        out = self.drop(out)
        out = self.norm2(self.conv2(out))
        return self.act(out + residual)


class AttentionGate(nn.Module):
    """Additive Attention Gate for U-Net skip connections."""
    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=False),
            nn.GroupNorm(4 if F_int % 4 == 0 else 1, F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=False),
            nn.GroupNorm(4 if F_int % 4 == 0 else 1, F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Sigmoid(),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.act(g1 + x1)
        alpha = self.psi(psi)
        return x * alpha


class ASPPBottleneck(nn.Module):
    """Multi-scale dilated context module at the U-Net bottleneck."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        mid = out_ch // 4
        g = 4 if mid % 4 == 0 else 1
        self.b1 = nn.Sequential(nn.Conv2d(in_ch, mid, 1, bias=False), nn.GroupNorm(g, mid), nn.SiLU(inplace=True))
        self.b2 = nn.Sequential(nn.Conv2d(in_ch, mid, 3, padding=2, dilation=2, bias=False), nn.GroupNorm(g, mid), nn.SiLU(inplace=True))
        self.b3 = nn.Sequential(nn.Conv2d(in_ch, mid, 3, padding=4, dilation=4, bias=False), nn.GroupNorm(g, mid), nn.SiLU(inplace=True))
        self.b4 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_ch, mid, 1, bias=True), nn.SiLU(inplace=True))
        g_out = 8 if out_ch % 8 == 0 else 4
        self.proj = nn.Sequential(
            nn.Conv2d(mid * 4, out_ch, 1, bias=False),
            nn.GroupNorm(g_out, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2:]
        p1 = self.b1(x)
        p2 = self.b2(x)
        p3 = self.b3(x)
        p4 = F.interpolate(self.b4(x), size=(h, w), mode="bilinear", align_corners=False)
        return self.proj(torch.cat([p1, p2, p3, p4], dim=1))


class AttentionResUNet(nn.Module):
    """
    4-level Attention Residual U-Net with ASPP Bottleneck.
    Input: (B, 1, H, W) normalized CLAHE grayscale radiograph (or zoomed mandibular ROI)
    Output: (B, 5, H, W) segmentation logits for:
      0: Background
      1: Right Primary 2nd Molar (Tooth 85)
      2: Right Permanent 2nd Premolar (Tooth 45)
      3: Left Primary 2nd Molar (Tooth 75)
      4: Left Permanent 2nd Premolar (Tooth 35)
    """
    def __init__(self, in_channels: int = 1, num_classes: int = 5, base_ch: int = 24):
        super().__init__()
        self.enc1 = ResConvBlock(in_channels, base_ch)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ResConvBlock(base_ch, base_ch * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ResConvBlock(base_ch * 2, base_ch * 4, dropout=0.05)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = ResConvBlock(base_ch * 4, base_ch * 8, dropout=0.10)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = ASPPBottleneck(base_ch * 8, base_ch * 8)

        self.up4 = nn.ConvTranspose2d(base_ch * 8, base_ch * 8, kernel_size=2, stride=2)
        self.att4 = AttentionGate(base_ch * 8, base_ch * 8, base_ch * 4)
        self.dec4 = ResConvBlock(base_ch * 16, base_ch * 4, dropout=0.05)

        self.up3 = nn.ConvTranspose2d(base_ch * 4, base_ch * 4, kernel_size=2, stride=2)
        self.att3 = AttentionGate(base_ch * 4, base_ch * 4, base_ch * 2)
        self.dec3 = ResConvBlock(base_ch * 8, base_ch * 2)

        self.up2 = nn.ConvTranspose2d(base_ch * 2, base_ch * 2, kernel_size=2, stride=2)
        self.att2 = AttentionGate(base_ch * 2, base_ch * 2, base_ch)
        self.dec2 = ResConvBlock(base_ch * 4, base_ch)

        self.up1 = nn.ConvTranspose2d(base_ch, base_ch, kernel_size=2, stride=2)
        self.att1 = AttentionGate(base_ch, base_ch, max(8, base_ch // 2))
        self.dec1 = ResConvBlock(base_ch * 2, base_ch)

        self.out_head = nn.Conv2d(base_ch, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        b = self.bottleneck(self.pool4(e4))

        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, self.att4(d4, e4)], dim=1))

        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, self.att3(d3, e3)], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, self.att2(d2, e2)], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, self.att1(d1, e1)], dim=1))

        return self.out_head(d1)


class MultiTaskAttentionResUNet(AttentionResUNet):
    """
    Multi-Task High-Resolution ROI Attention Residual U-Net for Stage 3B:
    Jointly predicts:
      1. Crisp 5-class tooth segmentation logits (B, 5, H, W)
      2. Differentiable Spatial-Attention tooth centroids (B, 4, 2) in normalized [0..1] ROI coordinates
      3. Direct mesiodistal crown widths (B, 4) in normalized [0..1] ROI width units via
         attention-pooled decoder features + spatial spread (directly supervised by clinical widths!).
    """
    def __init__(self, in_channels: int = 3, num_classes: int = 5, base_ch: int = 20):
        super().__init__(in_channels=in_channels, num_classes=num_classes, base_ch=base_ch)
        # Per-tooth width regression head taking [attention_pooled_dec1 (base_ch) + spread_x + spread_y + cx + cy]
        self.width_mlp = nn.Sequential(
            nn.Linear(base_ch + 4, 48),
            nn.SiLU(inplace=True),
            nn.Dropout(0.10),
            nn.Linear(48, 16),
            nn.SiLU(inplace=True),
            nn.Linear(16, 1),
            nn.Sigmoid(),  # Normalized crown width in (0, 1) of ROI width (typically 0.08 to 0.16)
        )

    def forward_multitask(self, x: torch.Tensor):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        b = self.bottleneck(self.pool4(e4))

        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, self.att4(d4, e4)], dim=1))
        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, self.att3(d3, e3)], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, self.att2(d2, e2)], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, self.att1(d1, e1)], dim=1))

        logits = self.out_head(d1)
        probs = F.softmax(logits, dim=1)

        B, _, H, W = probs.shape
        device = probs.device
        xs = torch.linspace(0.0, 1.0, W, device=device).view(1, 1, 1, W)
        ys = torch.linspace(0.0, 1.0, H, device=device).view(1, 1, H, 1)

        centroids = []
        pred_widths = []
        for c in range(1, 5):
            # Sharpened spatial attention weights over predicted tooth class c
            att = probs[:, c:c + 1, :, :] ** 1.5
            att_sum = att.sum(dim=(2, 3), keepdim=True) + 1e-6
            w_map = att / att_sum  # (B, 1, H, W)

            cx = (w_map * xs).sum(dim=(2, 3))  # (B, 1)
            cy = (w_map * ys).sum(dim=(2, 3))  # (B, 1)
            var_x = (w_map * ((xs - cx.view(B, 1, 1, 1)) ** 2)).sum(dim=(2, 3))
            var_y = (w_map * ((ys - cy.view(B, 1, 1, 1)) ** 2)).sum(dim=(2, 3))
            std_x = torch.sqrt(var_x + 1e-6)  # (B, 1)
            std_y = torch.sqrt(var_y + 1e-6)  # (B, 1)

            feat_c = (d1 * w_map).sum(dim=(2, 3))  # (B, base_ch)
            reg_in = torch.cat([feat_c, std_x, std_y, cx, cy], dim=1)
            # Scale sigmoid output to [0.03, 0.28] of ROI width (anatomically covers 3 mm to 22 mm!)
            w_norm = 0.03 + 0.25 * self.width_mlp(reg_in)

            centroids.append(torch.cat([cx, cy], dim=1))  # (B, 2)
            pred_widths.append(w_norm)  # (B, 1)

        centroids_t = torch.stack(centroids, dim=1)       # (B, 4, 2)
        pred_widths_t = torch.cat(pred_widths, dim=1)     # (B, 4)
        return logits, centroids_t, pred_widths_t

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.forward_multitask(x)
        return logits
