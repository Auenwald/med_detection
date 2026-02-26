import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation, SegformerModel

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



def cosine_align_loss(p2: torch.Tensor, p1_anchor: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    p2, p1_anchor: [B, D, H, W]
    returns scalar loss
    """
    p1 = p1_anchor / (p1_anchor.norm(dim=1, keepdim=True) + eps)
    p2 = p2 / (p2.norm(dim=1, keepdim=True) + eps)
    cos = (p1 * p2).sum(dim=1)  # [B,H,W]
    return (1.0 - cos).mean()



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
        # Sobel-Kerne (fixiert)
        sobel_x = torch.tensor([[1, 0, -1],
                                [2, 0, -2],
                                [1, 0, -1]], dtype=torch.float32)
        sobel_y = torch.tensor([[1, 2, 1],
                                [0, 0, 0],
                                [-1,-2,-1]], dtype=torch.float32)
        kx = sobel_x.view(1,1,3,3)
        ky = sobel_y.view(1,1,3,3)
        self.register_buffer("sobel_kx", kx)
        self.register_buffer("sobel_ky", ky)
        # DCT optional
        try:
            import torch_dct 
            self.has_dct = True
        except Exception:
            self.has_dct = False

    def _edge_1ch(self, x):  # x: [B,1,H,W]
        gx = F.conv2d(x, self.sobel_kx, padding=1)
        gy = F.conv2d(x, self.sobel_ky, padding=1)
        mag = torch.sqrt(gx*gx + gy*gy + 1e-12)
        # per-image z-Norm nur fürs Feature (nicht fürs Eingabebild)
        m = mag.mean(dim=[2,3], keepdim=True)
        s = mag.std(dim=[2,3], keepdim=True) + 1e-6
        return (mag - m) / s  # [B,1,H,W]

    def _fft_mag_1ch(self, x):  # x: [B,1,H,W]
        fft = torch.fft.fft2(x)                      # komplex
        fft_shift = torch.fft.fftshift(fft, dim=(-2,-1))
        mag = torch.abs(fft_shift)                   # [B,1,H,W]
        log_mag = torch.log1p(mag)
        m = log_mag.mean(dim=[2,3], keepdim=True)
        s = log_mag.std(dim=[2,3], keepdim=True) + 1e-6
        return (log_mag - m) / s

    def _dct_1ch(self, x):    # x: [B,1,H,W]
        if not self.has_dct:
            # Fallback: nutze FFT-Feature, aber markiere (einmalig)
            if not hasattr(self, "_warned_no_dct"):
                print("[HybridFeatureExtractor] torch_dct nicht installiert – DCT fällt auf FFT zurück.", flush=True)
                self._warned_no_dct = True
            return self._fft_mag_1ch(x)
        # echte 2D-DCT-II (pro Bild), benötigt torch_dct
        from torch_dct import dct_2d
        d = dct_2d(x)  # [B,1,H,W]
        m = d.mean(dim=[2,3], keepdim=True)
        s = d.std(dim=[2,3], keepdim=True) + 1e-6
        return (d - m) / s

    def forward(self, x):  # x: [B,1,H,W]
        mode = self.mode.lower()
        if mode == "edge":
            return self._edge_1ch(x)                           # [B,1,H,W]
        elif mode == "fft":
            return self._fft_mag_1ch(x)                        # [B,1,H,W]
        elif mode == "dct":
            return self._dct_1ch(x)                            # [B,1,H,W]
        elif mode == "fft_dct":
            a = self._fft_mag_1ch(x)
            b = self._dct_1ch(x)
            return torch.cat([a, b], dim=1)                    # [B,2,H,W]
        elif mode == "fft_dct_edge":
            a = self._fft_mag_1ch(x)
            b = self._dct_1ch(x)
            c = self._edge_1ch(x)
            return torch.cat([a, b, c], dim=1)                 # [B,3,H,W]
        else:
            # Default: edge
            return self._edge_1ch(x)

def _hybrid_in_channels(mode: str) -> int:
    mode = mode.lower()
    return {"edge":1, "fft":1, "dct":1, "fft_dct":2, "fft_dct_edge":3}.get(mode, 1)

# ---------- Wrapper ----------
class SegformerCrossAttentionWrapperV2Lite(nn.Module):
    """
    1-Kanal Input; Hybrid-Branch aus edge/fft/dct(+Stacks).
    Kompatibel zu HF: forward(pixel_values=...) -> logits
    """
    def __init__(
        self,
        segformer_name: str = "nvidia/mit-b5",
        num_classes: int = 2,
        mode: str = "fft_dct_edge",
        attn_dims=(64, 128, 256, 384),
        num_heads: int = 4,
        downsample_factor: float = 0.5,
        align_dim: int = 128,
        align_stages=(2, 3),          # align nur späte Stages
        align_detach_main: bool = True,
    ):
        super().__init__()
        self.mode = mode
        self.align_stages = tuple(align_stages)
        self.align_detach_main = align_detach_main
        base = SegformerForSemanticSegmentation.from_pretrained(segformer_name, num_labels=num_classes)
        self.encoder_main = base.segformer.encoder     # channel
        self.decoder      = base.decode_head
        self.config       = self.encoder_main.config

        # Hybrid-Encoder
        self.encoder_hyb  = SegformerModel(self.config).encoder

        # Erste Conv je Encoder anpassen
        _replace_first_conv_to_in_ch(self.encoder_main, in_channels=1)
        _replace_first_conv_to_in_ch(self.encoder_hyb, in_channels=_hybrid_in_channels(mode))

        # Cross-Attention + 1x1 Fusion
        self.cross = nn.ModuleList([
            MultiHeadCrossAttention(in_dim=c, attn_dim=d, num_heads=num_heads)
            for c, d in zip(self.config.hidden_sizes, attn_dims)
        ])
        self.fuse = nn.ModuleList([nn.Conv2d(c*2, c, kernel_size=1) for c in self.config.hidden_sizes])
        self.down = downsample_factor
        self.gates = nn.ParameterList([nn.Parameter(torch.zeros(1)) for _ in self.config.hidden_sizes])
        self.hybrid = HybridFeatureExtractor(mode=mode)


        # --- Alignment projection heads (Option 2) ---
        self.align_proj_main = nn.ModuleList([
            nn.Conv2d(c, align_dim, kernel_size=1) for c in self.config.hidden_sizes
        ])
        self.align_proj_hyb = nn.ModuleList([
            nn.Conv2d(c, align_dim, kernel_size=1) for c in self.config.hidden_sizes
        ])


    def forward(self, pixel_values: torch.Tensor, labels=None, return_align: bool = False, return_attention: bool = False):
        x = pixel_values.float()  # [B,1,H,W]
        with torch.no_grad():
            hfeat = self.hybrid(x).detach()  # [B,K,H,W]

        main_h = list(self.encoder_main(x,    output_hidden_states=True).hidden_states)
        hyb_h  = list(self.encoder_hyb(hfeat, output_hidden_states=True).hidden_states)

        # --- optional alignment loss ---
        align_loss = None
        if return_align:
            align_loss = 0.0
            for i in self.align_stages:
                p1 = self.align_proj_main[i](main_h[i])
                if self.align_detach_main:
                    p1 = p1.detach()
                p2 = self.align_proj_hyb[i](hyb_h[i])
                align_loss = align_loss + cosine_align_loss(p2, p1)

        fused = []
        for i in range(4):
            B, C, H, W = main_h[i].shape
            m_s = F.interpolate(main_h[i], scale_factor=self.down, mode="bilinear", align_corners=False)
            h_s = F.interpolate(hyb_h[i],  scale_factor=self.down, mode="bilinear", align_corners=False)

            m_flat = m_s.flatten(2).transpose(1, 2)  # (B,N,C)
            h_flat = h_s.flatten(2).transpose(1, 2)

            attn_out = self.cross[i](m_flat, h_flat)  # (B,N,C)
            alpha = torch.sigmoid(self.gates[i])
            fused_flat = m_flat + (1 - alpha) * attn_out

            fmap = fused_flat.transpose(1, 2).reshape(B, C, int(H*self.down), int(W*self.down))
            fmap = F.interpolate(fmap, size=(H, W), mode="bilinear", align_corners=False)

            cat = torch.cat([main_h[i], fmap], dim=1)  # (B,2C,H,W)
            fused.append(self.fuse[i](cat))            # (B,C,H,W)

        logits = self.decoder(fused)  # [B,num_classes,h,w]
        
        if return_align:
            return logits, align_loss
        return logits

# Convenience-Builder
def build_segformer_hybrid(checkpoint="nvidia/mit-b5", num_labels=2, mode="fft_dct_edge"):
    return SegformerCrossAttentionWrapperV2Lite(
        segformer_name=checkpoint,
        num_classes=num_labels,
        mode=mode,
        attn_dims=(64,128,256,384),
        num_heads=4,
        downsample_factor=0.5,
    )
