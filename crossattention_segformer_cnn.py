import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

# ---------- Hilfen ----------
def _replace_first_conv_to_in_ch(encoder, in_channels: int):
    old = encoder.patch_embeddings[0].proj
    new = nn.Conv2d(
        in_channels=in_channels,
        out_channels=old.out_channels,
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        bias=(old.bias is not None),
    )
    with torch.no_grad():
        if old.in_channels == 3 and in_channels == 1:
            new.weight[:] = old.weight.mean(dim=1, keepdim=True)
            if old.bias is not None:
                new.bias[:] = old.bias
        else:
            nn.init.kaiming_normal_(new.weight, nonlinearity="relu")
            if new.bias is not None:
                nn.init.zeros_(new.bias)
    encoder.patch_embeddings[0].proj = new

class MultiHeadCrossAttention(nn.Module):
    def __init__(self, in_dim, attn_dim=128, num_heads=4):
        super().__init__()
        assert attn_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads
        self.query = nn.Linear(in_dim, attn_dim)
        self.key   = nn.Linear(in_dim, attn_dim)
        self.value = nn.Linear(in_dim, attn_dim)
        self.out_proj = nn.Linear(attn_dim, in_dim)

    def forward(self, x_q, x_kv):
        B, Nq, _ = x_q.shape
        B, Nk, _ = x_kv.shape
        Q = self.query(x_q).view(B, Nq, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(x_kv).view(B, Nk, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(x_kv).view(B, Nk, self.num_heads, self.head_dim).transpose(1, 2)
        scores = (Q @ K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = scores.softmax(dim=-1)
        ctx = (attn @ V).transpose(1, 2).reshape(B, Nq, self.num_heads * self.head_dim)
        return self.out_proj(ctx)

# ---------- Feature-Extraktor: edge / fft / dct (+ stacks) ----------
class HybridFeatureExtractor(nn.Module):
    def __init__(self, mode: str = "edge"):
        super().__init__()
        self.mode = mode
        sobel_x = torch.tensor([[1, 0, -1],
                                [2, 0, -2],
                                [1, 0, -1]], dtype=torch.float32)
        sobel_y = torch.tensor([[1, 2, 1],
                                [0, 0, 0],
                                [-1,-2,-1]], dtype=torch.float32)
        self.register_buffer("sobel_kx", sobel_x.view(1,1,3,3))
        self.register_buffer("sobel_ky", sobel_y.view(1,1,3,3))
        try:
            import torch_dct  # noqa: F401
            self.has_dct = True
        except Exception:
            self.has_dct = False

    def _znorm(self, t):
        m = t.mean(dim=[2,3], keepdim=True)
        s = t.std(dim=[2,3], keepdim=True) + 1e-6
        return (t - m) / s

    def _edge_1ch(self, x):
        gx = F.conv2d(x, self.sobel_kx, padding=1)
        gy = F.conv2d(x, self.sobel_ky, padding=1)
        mag = torch.sqrt(gx*gx + gy*gy + 1e-12)
        return self._znorm(mag)

    def _fft_mag_1ch(self, x):
        fft = torch.fft.fft2(x)
        fft_shift = torch.fft.fftshift(fft, dim=(-2,-1))
        mag = torch.abs(fft_shift)
        log_mag = torch.log1p(mag)
        return self._znorm(log_mag)

    def _dct_1ch(self, x):
        if not self.has_dct:
            if not hasattr(self, "_warned_no_dct"):
                print("[HybridFeatureExtractor] torch_dct nicht installiert – DCT fällt auf FFT zurück.", flush=True)
                self._warned_no_dct = True
            return self._fft_mag_1ch(x)
        from torch_dct import dct_2d
        d = dct_2d(x)
        return self._znorm(d)

    def forward(self, x):
        mode = self.mode.lower()
        if mode == "edge":
            return self._edge_1ch(x)
        elif mode == "fft":
            return self._fft_mag_1ch(x)
        elif mode == "dct":
            return self._dct_1ch(x)
        elif mode == "fft_dct":
            return torch.cat([self._fft_mag_1ch(x), self._dct_1ch(x)], dim=1)
        elif mode == "fft_dct_edge":
            return torch.cat([self._fft_mag_1ch(x), self._dct_1ch(x), self._edge_1ch(x)], dim=1)
        else:
            return self._edge_1ch(x)

def _hybrid_in_channels(mode: str) -> int:
    mode = mode.lower()
    return {"edge":1, "fft":1, "dct":1, "fft_dct":2, "fft_dct_edge":3}.get(mode, 1)

# ---------- CNN Pyramid Encoder (weniger aggressiver Stem) ----------
class ConvGNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, groups=1, act=True, gn_groups=32):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, groups=groups, bias=False)
        g = min(gn_groups, out_ch)
        while out_ch % g != 0:
            g -= 1
        self.norm = nn.GroupNorm(num_groups=g, num_channels=out_ch)
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class DWSeparableBlock(nn.Module):
    def __init__(self, ch, expansion=1.0):
        super().__init__()
        mid = int(ch * expansion)
        self.pw1 = ConvGNAct(ch, mid, k=1, s=1, p=0) if mid != ch else nn.Identity()
        mid = mid if mid != ch else ch
        self.dw  = ConvGNAct(mid, mid, k=3, s=1, p=1, groups=mid)
        self.pw2 = ConvGNAct(mid, ch,  k=1, s=1, p=0)

    def forward(self, x):
        out = self.pw2(self.dw(self.pw1(x)))
        return out + x

class CNNPyramidEncoder(nn.Module):
    """
    Liefert 4 Feature-Maps: ~H/4, H/8, H/16, H/32
    Kanäle = hidden_sizes (MiT-B5 typ. [64,128,320,512])
    """
    def __init__(self, in_channels: int, hidden_sizes, blocks_per_stage=(2,2,2,2)):
        super().__init__()
        assert len(hidden_sizes) == 4
        c1, c2, c3, c4 = hidden_sizes

        # Weniger aggressiv: erst Detail sammeln (stride=1), dann runter auf /4
        self.stem = nn.Sequential(
            ConvGNAct(in_channels, c1, k=3, s=1, p=1),
            ConvGNAct(c1,         c1, k=3, s=1, p=1),
            ConvGNAct(c1,         c1, k=3, s=2, p=1),  # -> /2
            ConvGNAct(c1,         c1, k=3, s=2, p=1),  # -> /4
        )
        self.s1 = nn.Sequential(*[DWSeparableBlock(c1) for _ in range(blocks_per_stage[0])])

        self.down2 = ConvGNAct(c1, c2, k=3, s=2, p=1)  # -> /8
        self.s2 = nn.Sequential(*[DWSeparableBlock(c2) for _ in range(blocks_per_stage[1])])

        self.down3 = ConvGNAct(c2, c3, k=3, s=2, p=1)  # -> /16
        self.s3 = nn.Sequential(*[DWSeparableBlock(c3) for _ in range(blocks_per_stage[2])])

        self.down4 = ConvGNAct(c3, c4, k=3, s=2, p=1)  # -> /32
        self.s4 = nn.Sequential(*[DWSeparableBlock(c4) for _ in range(blocks_per_stage[3])])

    def forward(self, x):
        f1 = self.s1(self.stem(x))         # H/4
        f2 = self.s2(self.down2(f1))       # H/8
        f3 = self.s3(self.down3(f2))       # H/16
        f4 = self.s4(self.down4(f3))       # H/32
        return [f1, f2, f3, f4]

# ---------- Wrapper: F1 simple fusion, F2-4 cross-attn ----------
class SegformerCrossAttentionWrapper(nn.Module):
    """
    1-Kanal Input; Hybrid-Branch aus edge/fft/dct(+Stacks) -> CNN Pyramid.
    - F1: simple gated fusion (kein cross-attn)
    - F2-F4: cross-attn + gated residual + 1x1 fuse
    """
    def __init__(
        self,
        segformer_name: str = "nvidia/mit-b5",
        num_classes: int = 2,
        mode: str = "fft_dct_edge",
        attn_dims=(64, 128, 256, 384),
        num_heads: int = 4,
        downsample_factors=(0.25, 0.5, 1.0, 1.0),  # stage-dependent for cross-attn cost
        cnn_blocks_per_stage=(2,2,2,2),
        gates_init: float = 0.0, 
    ):
        super().__init__()
        self.mode = mode

        base = SegformerForSemanticSegmentation.from_pretrained(segformer_name, num_labels=num_classes)
        self.encoder_main = base.segformer.encoder
        self.decoder      = base.decode_head
        self.config       = self.encoder_main.config

        _replace_first_conv_to_in_ch(self.encoder_main, in_channels=1)

        hyb_in = _hybrid_in_channels(mode)
        self.encoder_hyb = CNNPyramidEncoder(
            in_channels=hyb_in,
            hidden_sizes=self.config.hidden_sizes,
            blocks_per_stage=cnn_blocks_per_stage,
        )

        self.cross = nn.ModuleList([
            MultiHeadCrossAttention(in_dim=c, attn_dim=d, num_heads=num_heads)
            for c, d in zip(self.config.hidden_sizes, attn_dims)
        ])
        self.fuse = nn.ModuleList([nn.Conv2d(c*2, c, kernel_size=1) for c in self.config.hidden_sizes])

        # learnable gates per stage (RGB-first init)
        self.gates = nn.ParameterList([nn.Parameter(torch.tensor([gates_init], dtype=torch.float32))
                                       for _ in self.config.hidden_sizes])

        self.down_factors = tuple(float(x) for x in downsample_factors)
        assert len(self.down_factors) == 4

        self.hybrid = HybridFeatureExtractor(mode=mode)

    def forward(self, pixel_values: torch.Tensor, labels=None, return_attention=False):
        x = pixel_values.float()  # [B,1,H,W]

        with torch.no_grad():
            hfeat = self.hybrid(x).detach()  # [B,K,H,W]

        main_h = list(self.encoder_main(x, output_hidden_states=True).hidden_states)  # 4 maps
        hyb_h  = list(self.encoder_hyb(hfeat))                                       # 4 maps

        fused = []
        for i in range(4):
            B, C, H, W = main_h[i].shape
            alpha = torch.sigmoid(self.gates[i])  # ~0 at init (RGB-first)

            if i == 0:
                # --- F1: simple gated fusion (kein cross-attn) ---
                # keep it local & cheap; optional: just concat and 1x1
                fmap = (1 - alpha) * hyb_h[i]
                cat = torch.cat([main_h[i], fmap], dim=1)   # (B,2C,H,W)
                fused.append(self.fuse[i](cat))             # (B,C,H,W)
                continue

            # --- F2-F4: cross-attn fusion ---
            down = self.down_factors[i]
            if down != 1.0:
                m_s = F.interpolate(main_h[i], scale_factor=down, mode="bilinear", align_corners=False)
                h_s = F.interpolate(hyb_h[i],  scale_factor=down, mode="bilinear", align_corners=False)
            else:
                m_s, h_s = main_h[i], hyb_h[i]

            m_flat = m_s.flatten(2).transpose(1, 2)  # (B,N,C)
            h_flat = h_s.flatten(2).transpose(1, 2)

            attn_out = self.cross[i](m_flat, h_flat)         # (B,N,C)
            fused_flat = m_flat + (1 - alpha) * attn_out     # gated residual

            # back to fmap at (down) res, then upsample to original
            Hs, Ws = m_s.shape[-2], m_s.shape[-1]
            fmap = fused_flat.transpose(1, 2).reshape(B, C, Hs, Ws)
            if (Hs, Ws) != (H, W):
                fmap = F.interpolate(fmap, size=(H, W), mode="bilinear", align_corners=False)

            cat = torch.cat([main_h[i], fmap], dim=1)
            fused.append(self.fuse[i](cat))

        logits = self.decoder(fused)  # [B,num_classes,h,w]
        return logits

# Convenience-Builder
def build_segformer_hybrid(checkpoint="nvidia/mit-b5", num_labels=2, mode="fft_dct_edge"):
    return SegformerCrossAttentionWrapper(
        segformer_name=checkpoint,
        num_classes=num_labels,
        mode=mode,
        attn_dims=(64,128,256,384),
        num_heads=4,
        downsample_factors=(0.5, 0.5, 1.0, 1.0),
        cnn_blocks_per_stage=(2,2,2,2),
        gates_init=0.0, 
    )
