"""
Deep Learning Architecture (v3) for Real-Time Dental Panoramic E-Space & Mesiodistal Width Analysis:

3-Stage Anatomically-Grounded Deep Learning Pipeline:
  - Stage 3A (`AttentionResUNet`, 1-ch, 128x256):
      Pure-visual full-OPG localization of the 4 target mandibular teeth (85, 45, 75, 35)
      across arbitrary scanners, borders, aspect ratios, and magnifications.
  - Stage 3B (`AttentionResUNet`, 3-ch, 192x384):
      High-resolution mandibular arch segmentation with Attention Gates + ASPP Bottleneck
      for crisp 5-class localization and crown center estimation.
  - Stage 3C (`ToothContactDSNTNet`, 4-ch, 96x96 physical 18mm x 18mm patch):
      Per-tooth high-resolution (0.1875 mm/pixel) enamel-boundary segmentation and
      Differentiable Spatial-to-Numerical Transform (DSNT) 2D Soft-Argmax Keypoint Network.
      Directly predicts the exact Left/Right mesiodistal contact heatmaps and enamel crown mask
      so mesiodistal width is measured directly from the tooth's physical enamel borders without
      collapsing to dataset means.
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
    Used for Stage 3A (Coarse Full-OPG 1-ch) and Stage 3B (High-Res Mandibular Arch 3-ch).
    """
    def __init__(self, in_channels: int = 1, num_classes: int = 5, base_ch: int = 20):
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
        # Calibrated foreground prior bias so Stage 3A/3B learn foreground immediately on Epoch 1
        with torch.no_grad():
            self.out_head.bias.zero_()
            if num_classes > 1:
                self.out_head.bias[1:] = -2.2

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


class ToothContactDSNTNet(nn.Module):
    """
    Stage 3C: Per-Tooth High-Resolution (96x96 = 18mm x 18mm @ 0.1875 mm/px)
    Enamel-Boundary Segmentation & DSNT (Differentiable Spatial-to-Numerical Transform)
    Contact-Point Keypoint Network.

    Input (B, 4, 96, 96):
      - ch0: Normalized CLAHE X-ray tooth patch (18mm x 18mm physical window)
      - ch1: Horizontal Sobel edge map (highlights vertical mesial/distal enamel walls)
      - ch2: Tooth-type indicator (+1.0 for Primary 2nd Molar, -1.0 for Permanent 2nd Premolar)
      - ch3: Stage 3B prior hint map (soft spatial probability around detected tooth)

    Outputs:
      - mask_logit: (B, 1, 96, 96) pixel-accurate tooth crown segmentation logit
      - kp_probs:   (B, 2, 96, 96) 2D spatial softmax probability maps for [Left Contact, Right Contact]
      - kp_coords:  (B, 2, 2) continuous sub-pixel DSNT coordinates in [0, 1] -> [[x_L, y_L], [x_R, y_R]]
    """
    def __init__(self, in_channels: int = 4, base_ch: int = 20):
        super().__init__()
        self.enc1 = ResConvBlock(in_channels, base_ch)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ResConvBlock(base_ch, base_ch * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ResConvBlock(base_ch * 2, base_ch * 4, dropout=0.05)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = ResConvBlock(base_ch * 4, base_ch * 6, dropout=0.10)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = ASPPBottleneck(base_ch * 6, base_ch * 6)

        self.up4 = nn.ConvTranspose2d(base_ch * 6, base_ch * 6, kernel_size=2, stride=2)
        self.att4 = AttentionGate(base_ch * 6, base_ch * 6, base_ch * 3)
        self.dec4 = ResConvBlock(base_ch * 12, base_ch * 4, dropout=0.05)

        self.up3 = nn.ConvTranspose2d(base_ch * 4, base_ch * 4, kernel_size=2, stride=2)
        self.att3 = AttentionGate(base_ch * 4, base_ch * 4, base_ch * 2)
        self.dec3 = ResConvBlock(base_ch * 8, base_ch * 2)

        self.up2 = nn.ConvTranspose2d(base_ch * 2, base_ch * 2, kernel_size=2, stride=2)
        self.att2 = AttentionGate(base_ch * 2, base_ch * 2, base_ch)
        self.dec2 = ResConvBlock(base_ch * 4, base_ch)

        self.up1 = nn.ConvTranspose2d(base_ch, base_ch, kernel_size=2, stride=2)
        self.att1 = AttentionGate(base_ch, base_ch, max(8, base_ch // 2))
        self.dec1 = ResConvBlock(base_ch * 2, base_ch)

        # Dedicated refined heads: enamel crown mask + 2 contact-point spatial heatmaps
        self.mask_head = nn.Sequential(
            nn.Conv2d(base_ch, base_ch, 3, padding=1, bias=False),
            nn.GroupNorm(4, base_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(base_ch, 1, 1),
        )
        self.kp_head = nn.Sequential(
            nn.Conv2d(base_ch, base_ch, 3, padding=1, bias=False),
            nn.GroupNorm(4, base_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(base_ch, 2, 1),
        )

    def forward(self, x: torch.Tensor):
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

        mask_logit = self.mask_head(d1)
        kp_logits = self.kp_head(d1)  # (B, 2, H, W)

        B, K, H, W = kp_logits.shape
        # 2D Spatial Softmax (DSNT)
        kp_probs = F.softmax(kp_logits.view(B, K, -1), dim=-1).view(B, K, H, W)

        xs = torch.linspace(0.0, 1.0, W, device=x.device).view(1, 1, 1, W)
        ys = torch.linspace(0.0, 1.0, H, device=x.device).view(1, 1, H, 1)
        cx = (kp_probs * xs).sum(dim=(2, 3))  # (B, 2)
        cy = (kp_probs * ys).sum(dim=(2, 3))  # (B, 2)
        kp_coords = torch.stack([cx, cy], dim=-1)  # (B, 2, 2): [:,0]=[x_L,y_L], [:,1]=[x_R,y_R]
        return mask_logit, kp_probs, kp_coords
