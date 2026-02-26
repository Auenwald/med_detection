import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation
import torchvision

# ---------- Hilfen ----------
def _replace_first_conv_to_in_ch_segformer(encoder, in_channels: int):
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

def _replace_first_conv_resnet(resnet: nn.Module, in_channels: int):
    old = resnet.conv1
    new = nn.Conv2d(
        in_channels=in_channels,
        out_channels=old.out_channels,
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        bias=(old.bias is not None),
    )
    with torch.no_grad():
        if old.in_channels == 3:
            if in_channels == 1:
                new.weight[:] = old.weight.mean(dim=1, keepdim=True)
            elif in_channels > 3:
                rep = (in_channels + 2) // 3
                w = old.weight.repeat(1, rep, 1, 1)[:, :in_channels, :, :]
                new.weight[:] = w * (3.0 / float(in_channels))
            else:
                new.weight[:, :in_channels, :, :] = old.weight[:, :in_channels, :, :]
                if in_channels < 3:
                    new.weight[:, -1:, :, :] = old.weight.mean(dim=1, keepdim=True)
            if old.bias is not None:
                new.bias[:] = old.bias
        else:
            nn.init.kaiming_normal_(new.weight, nonlinearity="relu")
            if new.bias is not None:
                nn.init.zeros_(new.bias)
    resnet.conv1 = new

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

# ---------- Feature-Extraktor ----------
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

class ResNetPyramid(nn.Module):
    def __init__(self, in_channels: int, depth: int = 34, pretrained: bool = True, freeze: bool = False):
        super().__init__()
        if depth == 18:
            weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            m = torchvision.models.resnet18(weights=weights)
        elif depth == 34:
            weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            m = torchvision.models.resnet34(weights=weights)
        else:
            raise ValueError("depth must be 18 or 34")

        _replace_first_conv_resnet(m, in_channels=in_channels)

        self.conv1 = m.conv1
        self.bn1   = m.bn1
        self.relu  = m.relu
        self.maxpool = m.maxpool
        self.layer1 = m.layer1
        self.layer2 = m.layer2
        self.layer3 = m.layer3
        self.layer4 = m.layer4

        if freeze:
            for p in self.parameters():
                p.requires_grad = False

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        g1 = self.layer1(x)
        g2 = self.layer2(g1)
        g3 = self.layer3(g2)
        g4 = self.layer4(g3)
        return [g1, g2, g3, g4]

# NEW: nichtlinearer Adapter für proj statt nur 1x1
class ProjAdapter(nn.Module):
    def __init__(self, cin: int, cout: int, use_groupnorm: bool = True):
        super().__init__()
        layers = [nn.Conv2d(cin, cout, kernel_size=1, bias=False)]
        if use_groupnorm:
            layers += [nn.GroupNorm(num_groups=32 if cout >= 32 else 1, num_channels=cout)]
        layers += [nn.GELU()]  # nonlinearity
        layers += [nn.Conv2d(cout, cout, kernel_size=3, padding=1, bias=False)]  # local context
        if use_groupnorm:
            layers += [nn.GroupNorm(num_groups=32 if cout >= 32 else 1, num_channels=cout)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# ---------- Wrapper ----------
class SegformerCrossAttentionWrapper(nn.Module):
    def __init__(
        self,
        segformer_name: str = "nvidia/mit-b5",
        num_classes: int = 2,
        mode: str = "fft_dct_edge",
        attn_dims=(64, 128, 256, 384),
        num_heads: int = 4,
        downsample_factors=(1.0, 0.5, 1.0, 1.0),
        gates_init: float = 0.0,
        cnn_pretrained: bool = True,
        cnn_freeze: bool = False,
        use_groupnorm_on_proj: bool = True,
    ):
        super().__init__()
        self.mode = mode

        base = SegformerForSemanticSegmentation.from_pretrained(segformer_name, num_labels=num_classes)
        self.encoder_main = base.segformer.encoder
        self.decoder      = base.decode_head
        self.config       = self.encoder_main.config
        hidden_sizes      = list(self.config.hidden_sizes)

        _replace_first_conv_to_in_ch_segformer(self.encoder_main, in_channels=1)

        self.hybrid = HybridFeatureExtractor(mode=mode)
        hyb_in = _hybrid_in_channels(mode)

        self.cnn = ResNetPyramid(in_channels=hyb_in, depth=34, pretrained=cnn_pretrained, freeze=cnn_freeze)
        res_ch = [64, 128, 256, 512]

        # proj ist jetzt ProjAdapter statt nur Conv1x1(+GN)
        self.proj = nn.ModuleList([
            ProjAdapter(cin, cout, use_groupnorm=use_groupnorm_on_proj)  #
            for cin, cout in zip(res_ch, hidden_sizes)
        ])

        self.cross = nn.ModuleList([
            MultiHeadCrossAttention(in_dim=c, attn_dim=d, num_heads=num_heads)
            for c, d in zip(hidden_sizes, attn_dims)
        ])
        self.fuse = nn.ModuleList([nn.Conv2d(c*2, c, kernel_size=1) for c in hidden_sizes])

        self.gates = nn.ParameterList([
            nn.Parameter(torch.tensor([gates_init], dtype=torch.float32)) for _ in hidden_sizes
        ])

        self.down_factors = tuple(float(x) for x in downsample_factors)
        assert len(self.down_factors) == 4

    def forward(self, pixel_values: torch.Tensor, labels=None, return_attention=False):
        x = pixel_values.float()

        with torch.no_grad():
            hfeat = self.hybrid(x).detach()

        main_h = list(self.encoder_main(x, output_hidden_states=True).hidden_states)

        cnn_feats = self.cnn(hfeat)
        hyb_h = [self.proj[i](cnn_feats[i]) for i in range(4)]  # same interface

        fused = []
        for i in range(4):
            B, C, H, W = main_h[i].shape
            alpha = torch.sigmoid(self.gates[i])

            if i == 0:
                fmap = (1 - alpha) * hyb_h[i]
                cat = torch.cat([main_h[i], fmap], dim=1)
                fused.append(self.fuse[i](cat))
                continue

            down = self.down_factors[i]
            if down != 1.0:
                m_s = F.interpolate(main_h[i], scale_factor=down, mode="bilinear", align_corners=False)
                h_s = F.interpolate(hyb_h[i],  scale_factor=down, mode="bilinear", align_corners=False)
            else:
                m_s, h_s = main_h[i], hyb_h[i]

            m_flat = m_s.flatten(2).transpose(1, 2)
            h_flat = h_s.flatten(2).transpose(1, 2)

            attn_out  = self.cross[i](m_flat, h_flat)
            fused_flat = m_flat + (1 - alpha) * attn_out

            Hs, Ws = m_s.shape[-2], m_s.shape[-1]
            fmap = fused_flat.transpose(1, 2).reshape(B, C, Hs, Ws)
            if (Hs, Ws) != (H, W):
                fmap = F.interpolate(fmap, size=(H, W), mode="bilinear", align_corners=False)

            cat = torch.cat([main_h[i], fmap], dim=1)
            fused.append(self.fuse[i](cat))

        logits = self.decoder(fused)
        return logits

def build_segformer_hybrid(
    checkpoint="nvidia/mit-b5",
    num_labels=2,
    mode="fft_dct_edge",
    cnn_pretrained=True,
    cnn_freeze=False
):
    return SegformerCrossAttentionWrapper(
        segformer_name=checkpoint,
        num_classes=num_labels,
        mode=mode,
        attn_dims=(64,128,256,384),
        num_heads=4,
        downsample_factors=(1.0, 0.5, 1.0, 1.0),
        gates_init=-0.0,
        cnn_pretrained=cnn_pretrained,
        cnn_freeze=cnn_freeze,
        use_groupnorm_on_proj=True,
    )
