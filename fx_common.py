# fx_common.py — shared by the training notebook AND the offline inference.py.
#
# Pure PyTorch / NumPy / Pillow. No timm, no transformers, no hub code: the evaluator has no internet and
# installs extra packages only from wheels/, and timm's wheel would drag torch itself into wheels/.
# The architectures below are written to be *state-dict compatible* with timm, so the notebook downloads
# pretrained weights with timm ONCE, copies them into these classes (strict=True) and checks numerically that
# both produce the same output. Training and inference then run exactly this code.
#
# Contents
#   1. image I/O, reflection padding (== cv2.BORDER_REFLECT_101), crops, symmetric forensic augmentations
#   2. datasets (multi-view extraction / training / inference)
#   3. architectures: ViT (CLIP ViT-L/14, DINOv2 ViT-L/14), ConvNeXt, SRM filter bank, FFT stream, heads
#   4. generator-balanced batch sampler, LOGO helpers, competition metric, temperature scaling
#   5. int8 weight-only checkpoint compression, builders used by inference.py
import io
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile, ImageFilter, ImageOps

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
CROP_A = 224            # CLIP / DINOv2 native resolution (14 px patches -> 16x16 grid)
CROP_BC = 384           # ConvNeXt-L / SRM-FFT branch: unresized 384x384 crops
A_CROPS = ("center", "tl", "tr", "bl", "br", "flip")     # per-image crops computed for Branch A
BC_VIEWS = ("center", "flip", "tl")                       # 3-view TTA for Branches B and C
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------------------------------------
# 1. Image I/O, padding, crops, augmentations
# ----------------------------------------------------------------------------------------------------------
def load_rgb(path):
    """Any file -> HxWx3 uint8 RGB. EXIF rotation applied, alpha composited on white, gray/CMYK/P -> RGB."""
    with Image.open(path) as im:
        im.load()
        try:
            im = ImageOps.exif_transpose(im)
        except Exception:
            pass
        if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        arr = np.asarray(im, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3 or min(arr.shape[:2]) < 1:
        raise ValueError(f"unexpected decoded shape {arr.shape}")
    return np.ascontiguousarray(arr)


def reflect_pad_to(arr, size):
    """Centered reflection padding up to at least size x size.
    np.pad(mode='reflect') does not repeat the edge pixel, i.e. it equals cv2.BORDER_REFLECT_101. It is applied
    repeatedly because one reflection can add at most (side - 1) pixels (matters for tiny images)."""
    h, w = arr.shape[:2]
    while h < size or w < size:
        ph, pw = max(0, size - h), max(0, size - w)
        if min(h, w) == 1:                               # nothing to reflect: replicate the single row/col
            return np.pad(arr, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)), mode="edge")
        ph, pw = min(ph, h - 1), min(pw, w - 1)
        arr = np.pad(arr, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)), mode="reflect")
        h, w = arr.shape[:2]
    return arr


def crop_at(arr, size, where="center"):
    """Unresized size x size crop. where: center | tl | tr | bl | br | flip (= horizontally flipped center)."""
    arr = reflect_pad_to(arr, size)
    h, w = arr.shape[:2]
    if where in ("center", "flip"):
        y, x = (h - size) // 2, (w - size) // 2
    elif where == "tl":
        y, x = 0, 0
    elif where == "tr":
        y, x = 0, w - size
    elif where == "bl":
        y, x = h - size, 0
    elif where == "br":
        y, x = h - size, w - size
    else:
        raise ValueError(where)
    out = arr[y:y + size, x:x + size]
    if where == "flip":
        out = out[:, ::-1]
    return np.ascontiguousarray(out)


def random_crop(arr, size, rng):
    arr = reflect_pad_to(arr, size)
    h, w = arr.shape[:2]
    y, x = int(rng.integers(0, h - size + 1)), int(rng.integers(0, w - size + 1))
    return arr[y:y + size, x:x + size]


def _jpeg(arr, q):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=int(q), subsampling=int(q < 90) * 2)
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def augment_train(arr, size, rng, p_jpeg=0.5, p_resample=0.3, p_degrade=0.2, p_padaug=0.25):
    """Symmetric forensic augmentation: the SAME distribution is applied to real and fake images, so neither
    JPEG traces, resampling traces, blur/noise level nor reflection padding can act as a label shortcut.
    No full-image resize to the network size is ever done (generator traces survive), no Mixup / CutMix."""
    h, w = arr.shape[:2]
    win = 2 * size                                           # bounded work window (no resize, just a crop)
    if h > win or w > win:
        y, x = int(rng.integers(0, max(1, h - win + 1))), int(rng.integers(0, max(1, w - win + 1)))
        arr = arr[y:y + win, x:x + win]
        h, w = arr.shape[:2]
    if rng.random() < p_padaug:
        # pad-shortcut breaker: small native images (128/256 px generators) are reflection padded at test time;
        # here ANY image (real or fake) may be reduced to a small native window, so padding is label-neutral
        side = int(rng.integers(size // 3, size))
        sh, sw = min(side, h), min(side, w)
        y, x = int(rng.integers(0, h - sh + 1)), int(rng.integers(0, w - sw + 1))
        arr = arr[y:y + sh, x:x + sw]
        h, w = arr.shape[:2]
    if rng.random() < p_jpeg:
        arr = _jpeg(np.ascontiguousarray(arr), rng.integers(65, 101))
    if rng.random() < p_resample and min(h, w) >= 16:
        s = float(rng.uniform(0.5, 1.0))
        down = Image.BILINEAR if rng.random() < 0.5 else Image.BICUBIC
        up = Image.BILINEAR if rng.random() < 0.5 else Image.BICUBIC
        im = Image.fromarray(np.ascontiguousarray(arr))
        im = im.resize((max(8, round(w * s)), max(8, round(h * s))), down).resize((w, h), up)
        arr = np.asarray(im, dtype=np.uint8)
    if rng.random() < p_degrade:
        if rng.random() < 0.5:
            im = Image.fromarray(np.ascontiguousarray(arr)).filter(ImageFilter.GaussianBlur(float(rng.uniform(0.2, 1.2))))
            arr = np.asarray(im, dtype=np.uint8)
        else:
            noise = rng.normal(0.0, float(rng.uniform(1.0, 6.0)), arr.shape)
            arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def content_hashes(path):
    """(SHA-256 of decoded RGB pixels + shape, 64-bit 8x8 dHash, readable). Used for dedup / leak purge."""
    import hashlib
    try:
        arr = load_rgb(path)
        sha = hashlib.sha256(arr.tobytes() + str(arr.shape).encode()).hexdigest()
        g = np.asarray(Image.fromarray(arr).convert("L").resize((9, 8), Image.LANCZOS), np.int16)
        bits = (g[:, 1:] > g[:, :-1]).flatten()
        return sha, int(np.packbits(bits).view(">u8")[0]), True
    except Exception:
        return "", 0, False


def to_chw(arr):
    return torch.from_numpy(np.ascontiguousarray(arr).transpose(2, 0, 1).copy())


def a_crops(arr):
    """Branch A crops: [6, 3, 224, 224] uint8 in A_CROPS order."""
    return torch.stack([to_chw(crop_at(arr, CROP_A, w)) for w in A_CROPS])


def bc_views(arr):
    """Branches B/C TTA views: [3, 3, 384, 384] uint8 in BC_VIEWS order."""
    return torch.stack([to_chw(crop_at(arr, CROP_BC, w)) for w in BC_VIEWS])


# ----------------------------------------------------------------------------------------------------------
# 2. Datasets
# ----------------------------------------------------------------------------------------------------------
def _item_rng(seed, idx):
    return np.random.default_rng([int(seed) & 0x7FFFFFFF, int(idx)])


class MultiCropDataset(torch.utils.data.Dataset):
    """Branch A feature extraction. pass_seed < 0: clean image; else a deterministic augmented copy
    (seed = pass_seed, idx). Returns ([6,3,224,224] uint8, idx)."""

    def __init__(self, paths, pass_seed=-1):
        self.paths, self.pass_seed = list(map(str, paths)), int(pass_seed)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        arr = load_rgb(self.paths[i])
        if self.pass_seed >= 0:
            rng = _item_rng(self.pass_seed, i)
            arr = augment_train(arr, CROP_A, rng)
            arr = random_crop(arr, CROP_A + 32, rng) if min(arr.shape[:2]) > CROP_A + 32 else arr
        return a_crops(arr), i


class TrainCropDataset(torch.utils.data.Dataset):
    """Branches B/C training: one augmented random unresized crop + random h-flip. Returns ([3,S,S] uint8, y)."""

    def __init__(self, paths, labels, size=CROP_BC, seed=42):
        self.paths, self.labels, self.size, self.seed = list(map(str, paths)), np.asarray(labels), size, seed

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, int(i), int(torch.randint(0, 2 ** 31 - 1, (1,)).item())])
        arr = augment_train(load_rgb(self.paths[i]), self.size, rng)
        arr = random_crop(arr, self.size, rng)
        if rng.random() < 0.5:
            arr = arr[:, ::-1]
        return to_chw(arr), torch.tensor(float(self.labels[i]))


class ViewsDataset(torch.utils.data.Dataset):
    """Deterministic 3-view TTA for Branches B/C (OOF, official val). Returns ([3,3,S,S] uint8, idx)."""

    def __init__(self, paths):
        self.paths = list(map(str, paths))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return bc_views(load_rgb(self.paths[i])), i


class InferenceDataset(torch.utils.data.Dataset):
    """Everything all three branches need for one test image. Unreadable files never raise: ok=False."""

    def __init__(self, paths):
        self.paths = list(map(str, paths))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            arr = load_rgb(self.paths[i])
            return {"idx": i, "ok": True, "a": a_crops(arr), "bc": bc_views(arr)}
        except Exception:
            return {"idx": i, "ok": False, "a": torch.zeros(len(A_CROPS), 3, CROP_A, CROP_A, dtype=torch.uint8),
                    "bc": torch.zeros(len(BC_VIEWS), 3, CROP_BC, CROP_BC, dtype=torch.uint8)}


# ----------------------------------------------------------------------------------------------------------
# 3. Architectures (timm state-dict compatible)
# ----------------------------------------------------------------------------------------------------------
def _normalize(x_uint8, mean, std):
    x = x_uint8.float().div_(255.0)
    m = torch.tensor(mean, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


def drop_path(x, p, training):
    if p == 0.0 or not training:
        return x
    keep = torch.empty((x.shape[0],) + (1,) * (x.ndim - 1), device=x.device, dtype=x.dtype).bernoulli_(1 - p)
    return x * keep / (1 - p)


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class LayerScale(nn.Module):
    def __init__(self, dim, init=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(init * torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


class Mlp(nn.Module):
    def __init__(self, dim, hidden, act):
        super().__init__()
        self.fc1, self.act, self.fc2 = nn.Linear(dim, hidden), act, nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv, self.proj = nn.Linear(dim, dim * 3), nn.Linear(dim, dim)

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class ViTBlock(nn.Module):
    def __init__(self, dim, heads, act, eps, layerscale):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(dim, eps=eps), Attention(dim, heads)
        self.ls1 = LayerScale(dim) if layerscale else nn.Identity()
        self.norm2, self.mlp = nn.LayerNorm(dim, eps=eps), Mlp(dim, dim * 4, act)
        self.ls2 = LayerScale(dim) if layerscale else nn.Identity()

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    def __init__(self, patch, dim, bias):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, patch, patch, bias=bias)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class VisionTransformer(nn.Module):
    """timm VisionTransformer subset: class token, absolute pos-embed, optional norm_pre (CLIP),
    optional LayerScale (DINOv2), CLS pooling, optional linear head (CLIP's 1024->768 projection)."""

    def __init__(self, img_size=224, patch=14, dim=1024, depth=24, heads=16, act="gelu", eps=1e-6,
                 pre_norm=False, layerscale=False, patch_bias=True, num_classes=0, mean=IMNET_MEAN, std=IMNET_STD):
        super().__init__()
        self.mean, self.std = tuple(mean), tuple(std)
        act_layer = QuickGELU() if act == "quickgelu" else nn.GELU()
        self.patch_embed = PatchEmbed(patch, dim, patch_bias)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, (img_size // patch) ** 2 + 1, dim))
        self.norm_pre = nn.LayerNorm(dim, eps=eps) if pre_norm else nn.Identity()
        self.blocks = nn.Sequential(*[ViTBlock(dim, heads, act_layer, eps, layerscale) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=eps)
        self.head = nn.Linear(dim, num_classes) if num_classes else nn.Identity()
        self.out_dim = num_classes or dim

    def forward_tensor(self, x):                    # x: normalized float [B,3,H,W]
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1).to(x.dtype), x], 1) + self.pos_embed.to(x.dtype)
        x = self.blocks(self.norm_pre(x))
        return self.head(self.norm(x)[:, 0])

    def forward(self, x_uint8):
        return self.forward_tensor(_normalize(x_uint8, self.mean, self.std))


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        return F.layer_norm(x.permute(0, 2, 3, 1), self.normalized_shape, self.weight, self.bias, self.eps).permute(0, 3, 1, 2)


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, dp=0.0):
        super().__init__()
        self.conv_dw = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, dim * 4, nn.GELU())
        self.gamma = nn.Parameter(1e-6 * torch.ones(dim))
        self.dp = dp

    def forward(self, x):
        y = self.mlp(self.norm(self.conv_dw(x).permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
        return x + drop_path(y * self.gamma.view(1, -1, 1, 1), self.dp, self.training)


class ConvNeXtStage(nn.Module):
    def __init__(self, cin, cout, depth, dps):
        super().__init__()
        self.downsample = nn.Identity() if cin == cout else nn.Sequential(LayerNorm2d(cin, eps=1e-6), nn.Conv2d(cin, cout, 2, 2))
        self.blocks = nn.Sequential(*[ConvNeXtBlock(cout, dps[i]) for i in range(depth)])
        self.grad_checkpointing = False

    def forward(self, x):
        x = self.downsample(x)
        if self.grad_checkpointing and self.training and torch.is_grad_enabled():
            for b in self.blocks:
                x = torch.utils.checkpoint.checkpoint(b, x, use_reentrant=False)
            return x
        return self.blocks(x)


class ConvNeXtHead(nn.Module):
    def __init__(self, dim, num_classes):
        super().__init__()
        self.norm = LayerNorm2d(dim, eps=1e-6)
        self.fc = nn.Linear(dim, num_classes) if num_classes else nn.Identity()

    def forward(self, x, pre_logits=False):
        x = self.norm(x.mean((2, 3), keepdim=True)).flatten(1)
        return x if pre_logits else self.fc(x)


CONVNEXT_SPECS = {"large": ((3, 3, 27, 3), (192, 384, 768, 1536)),
                  "base": ((3, 3, 27, 3), (128, 256, 512, 1024)),
                  "small": ((3, 3, 27, 3), (96, 192, 384, 768)),
                  "tiny": ((3, 3, 9, 3), (96, 192, 384, 768)),
                  "test": ((1, 1, 2, 1), (16, 32, 64, 128))}


class ConvNeXt(nn.Module):
    def __init__(self, size="large", in_chans=3, num_classes=1, drop_path_rate=0.0):
        super().__init__()
        depths, dims = CONVNEXT_SPECS[size]
        self.stem = nn.Sequential(nn.Conv2d(in_chans, dims[0], 4, 4), LayerNorm2d(dims[0], eps=1e-6))
        dps = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        stages, cin, k = [], dims[0], 0
        for d, c in zip(depths, dims):
            stages.append(ConvNeXtStage(cin, c, d, dps[k:k + d]))
            cin, k = c, k + d
        self.stages = nn.Sequential(*stages)
        self.head = ConvNeXtHead(dims[-1], num_classes)
        self.num_features = dims[-1]

    def set_grad_checkpointing(self, on=True):
        for s in self.stages:
            s.grad_checkpointing = on

    def forward(self, x, pre_logits=False):
        return self.head(self.stages(self.stem(x)), pre_logits)


class BranchB(nn.Module):
    """High-resolution spatial forensic backbone: ConvNeXt on unresized 384 px crops, 1 logit."""

    def __init__(self, size="large", drop_path_rate=0.0):
        super().__init__()
        self.net = ConvNeXt(size, 3, 1, drop_path_rate)

    def forward(self, x_uint8):
        return self.net(_normalize(x_uint8, IMNET_MEAN, IMNET_STD)).squeeze(1)


def srm_kernels():
    k1 = np.array([[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]], np.float32) / 4.0
    k2 = np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], np.float32) / 12.0
    k3 = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], np.float32) / 2.0
    return np.stack([k1, k2, k3])


class SRMFilter(nn.Module):
    """Fixed (non-trainable) SRM high-pass bank: 3 kernels x 3 colour channels = 9 residual maps on the 0-255
    scale, truncated to [-T, T] (TLU, T=3) and scaled to [-1, 1]. Content (semantics) is removed, noise stays."""

    def __init__(self, threshold=3.0):
        super().__init__()
        k = torch.from_numpy(srm_kernels())                                 # [3,5,5]
        w = k.unsqueeze(1).repeat(3, 1, 1, 1)                               # [9,1,5,5]: channel c -> kernels 0..2
        self.register_buffer("weight", w, persistent=True)
        self.weight.requires_grad_(False)
        self.threshold = threshold

    def forward(self, x_uint8):
        x = F.pad(x_uint8.float(), (2, 2, 2, 2), mode="reflect")
        r = F.conv2d(x, self.weight.float(), groups=3)
        return r.clamp(-self.threshold, self.threshold) / self.threshold


def fft_logmag(x_uint8):
    """Per-channel 2D FFT log-magnitude spectrum (fftshift, per-image per-channel standardised). Computed in fp32
    (cuFFT half precision only supports power-of-two sizes; 384 is not)."""
    with torch.autocast(device_type=x_uint8.device.type, enabled=False):
        x = x_uint8.float() / 255.0
        x = x - x.mean((2, 3), keepdim=True)
        mag = torch.log1p(torch.fft.fftshift(torch.fft.fft2(x, norm="ortho"), dim=(-2, -1)).abs())
        return (mag - mag.mean((2, 3), keepdim=True)) / (mag.std((2, 3), keepdim=True) + 1e-6)


def _cbr(cin, cout, k, s):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class FFTStream(nn.Module):
    """Small CNN over the log-magnitude spectrum. Spectral peaks sit at FIXED positions (upsampling grids /
    checkerboards), so the map is pooled to 4x4 and flattened instead of being globally averaged."""

    def __init__(self, out_dim=256, width=32):
        super().__init__()
        w = width
        self.body = nn.Sequential(_cbr(3, w, 5, 2), _cbr(w, 2 * w, 3, 2), _cbr(2 * w, 4 * w, 3, 2),
                                  _cbr(4 * w, 4 * w, 3, 2), _cbr(4 * w, 8 * w, 3, 2))
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(8 * w * 16, out_dim), nn.GELU())

    def forward(self, spec):
        return self.fc(self.pool(self.body(spec)))


class BranchC(nn.Module):
    """Frequency & noise-residual dual stream: [SRM 9-ch residuals -> ConvNeXt] || [FFT spectrum -> FFTStream]
    -> concat -> dropout -> logit. No RGB input: this branch is deliberately blind to image semantics."""

    def __init__(self, size="base", fft_dim=256, drop_path_rate=0.0, dropout=0.2):
        super().__init__()
        self.srm = SRMFilter()
        self.backbone = ConvNeXt(size, in_chans=9, num_classes=0, drop_path_rate=drop_path_rate)
        self.fft = FFTStream(fft_dim)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.backbone.num_features + fft_dim, 1))

    def forward(self, x_uint8):
        f_sp = self.backbone(self.srm(x_uint8), pre_logits=True)
        f_fr = self.fft(fft_logmag(x_uint8))
        return self.head(torch.cat([f_sp, f_fr.to(f_sp.dtype)], 1)).squeeze(1)


class FoundationExtractor(nn.Module):
    """Frozen CLIP ViT-L/14 (768-d projected) + DINOv2 ViT-L/14 (1024-d CLS): each L2-normalised -> 1792-d."""

    def __init__(self, clip_cfg, dino_cfg):
        super().__init__()
        self.clip, self.dino = VisionTransformer(**clip_cfg), VisionTransformer(**dino_cfg)
        self.dims = (self.clip.out_dim, self.dino.out_dim)

    @torch.no_grad()
    def forward(self, x_uint8):
        return torch.cat([F.normalize(self.clip(x_uint8).float(), dim=-1),
                          F.normalize(self.dino(x_uint8).float(), dim=-1)], -1)


def a_views_from_crops(feats, dims):
    """feats [B, 6, D] in A_CROPS order -> 3 TTA views [B, 3, D]: center, flip, 5-crop mean (re-normalised
    per backbone so every view lives on the same two unit spheres)."""
    multi = feats[:, :5].mean(1)
    multi = torch.cat([F.normalize(p, dim=-1) for p in torch.split(multi, list(dims), -1)], -1)
    return torch.stack([feats[:, 0], feats[:, 5], multi], 1)


class CosineHead(nn.Module):
    """Branch A probe: Linear -> GELU -> Dropout -> cosine classifier (normalised features and weights, learnable
    scale). Bounded logits + weight decay keep the probe from over-fitting the 7 training generators."""

    def __init__(self, in_dim=1792, hidden=512, dropout=0.3, scale=10.0):
        super().__init__()
        self.fc = nn.Linear(in_dim, hidden)
        self.drop = nn.Dropout(dropout)
        self.w = nn.Parameter(torch.randn(hidden) / math.sqrt(hidden))
        self.log_scale = nn.Parameter(torch.tensor(math.log(scale)))
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, f):
        h = self.drop(F.gelu(self.fc(self.drop(f.float()))))
        cos = F.normalize(h, dim=-1) @ F.normalize(self.w, dim=0)
        return self.log_scale.exp() * cos + self.bias


# ----------------------------------------------------------------------------------------------------------
# 4. Sampler, metric, calibration
# ----------------------------------------------------------------------------------------------------------
class GeneratorBalancedBatchSampler(torch.utils.data.Sampler):
    """Every batch: half REAL, the other half split equally over the fake generators present (remainder spread
    randomly). Each group is walked through a reshuffled permutation, so small generators are not
    under-sampled and big ones are not over-represented."""

    def __init__(self, groups, batch_size, num_batches, seed=42, real_name="real"):
        self.groups = np.asarray(groups).astype(str)
        self.batch_size, self.num_batches, self.seed, self.epoch = int(batch_size), int(num_batches), int(seed), 0
        self.real = real_name
        self.fakes = sorted(g for g in np.unique(self.groups) if g != real_name)
        self.index = {g: np.flatnonzero(self.groups == g) for g in [real_name] + self.fakes}
        assert len(self.index[real_name]) > 0 and self.fakes, "need real images and at least one generator"

    def set_epoch(self, e):
        self.epoch = int(e)

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        perms = {g: rng.permutation(ix) for g, ix in self.index.items()}
        ptr = {g: 0 for g in perms}

        def take(g, k):
            out = []
            while k > 0:
                if ptr[g] >= len(perms[g]):
                    perms[g], ptr[g] = rng.permutation(self.index[g]), 0
                n = min(k, len(perms[g]) - ptr[g])
                out.extend(perms[g][ptr[g]:ptr[g] + n].tolist())
                ptr[g] += n
                k -= n
            return out

        n_real = self.batch_size // 2
        n_fake = self.batch_size - n_real
        for _ in range(self.num_batches):
            per = np.full(len(self.fakes), n_fake // len(self.fakes))
            per[rng.choice(len(self.fakes), n_fake % len(self.fakes), replace=False)] += 1
            batch = take(self.real, n_real)
            for g, k in zip(self.fakes, per):
                batch += take(g, int(k))
            yield [int(i) for i in rng.permutation(batch)]


def metrics(y, pred):
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    acc = float((pred == y).mean()) if len(y) else 0.0
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return dict(score=0.40 * f1 + 0.25 * acc + 0.20 * prec + 0.15 * rec, f1=f1, accuracy=acc, precision=prec, recall=rec)


def competition_score(y, prob, thr):
    return metrics(y, (np.asarray(prob) >= thr).astype(int))["score"]


def fit_temperature(logits, y, max_iter=200):
    """Temperature scaling with L-BFGS on NLL. logits [N] or [N, V] (each view is a sample)."""
    z = torch.as_tensor(np.asarray(logits, np.float64))
    t = torch.as_tensor(np.asarray(y, np.float64))
    if z.ndim == 2:
        t = t[:, None].expand_as(z)
    log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.5, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(z / log_t.exp(), t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp().clamp(0.05, 50.0))


def calibrated_prob(view_logits, temperature):
    """[N, V] raw logits -> [N] mean over views of sigmoid(logit / T)."""
    z = np.asarray(view_logits, np.float64) / float(temperature)
    return (1.0 / (1.0 + np.exp(-z))).mean(-1)


# ----------------------------------------------------------------------------------------------------------
# 5. Checkpoint compression + builders
# ----------------------------------------------------------------------------------------------------------
def quantize_state_dict(sd, min_numel=65536):
    """Weight-only symmetric per-output-channel int8 for large matrices / convs (frozen ViTs); rest fp16."""
    out = {}
    for k, v in sd.items():
        v = v.detach().cpu()
        if v.is_floating_point() and v.ndim >= 2 and v.numel() >= min_numel:
            w = v.float().reshape(v.shape[0], -1)
            scale = (w.abs().amax(1).clamp_min(1e-12) / 127.0)
            out[k + "::q"] = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8).reshape(v.shape)
            out[k + "::s"] = scale.to(torch.float32)
        else:
            out[k] = v.half() if v.is_floating_point() else v
    return out


def dequantize_state_dict(sd, dtype=torch.float32):
    out = {}
    for k, v in sd.items():
        if k.endswith("::s"):
            continue
        if k.endswith("::q"):
            base = k[:-3]
            s = sd[base + "::s"].float()
            out[base] = (v.float().reshape(v.shape[0], -1) * s[:, None]).reshape(v.shape).to(dtype)
        else:
            out[k] = v.to(dtype) if v.is_floating_point() else v
    return out


def half_state_dict(sd):
    return {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in sd.items()}


def build_branch_a(cfg):
    return FoundationExtractor(cfg["clip"], cfg["dino"])


def build_branch_b(cfg):
    return BranchB(cfg["size"])


def build_branch_c(cfg):
    return BranchC(cfg["size"], cfg.get("fft_dim", 256))


def load_weights(model, path, quantized=False):
    """Offline load from a local file only (map_location cpu, weights_only, strict)."""
    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    sd = dequantize_state_dict(sd) if quantized else {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    return model


def load_ensemble(weights_dir, device):
    """Builds every architecture from ensemble_config.json (no pretrained download, ever) and loads ./weights/."""
    weights_dir = Path(weights_dir)
    cfg = json.loads((weights_dir / "ensemble_config.json").read_text())
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    a = load_weights(build_branch_a(cfg["branch_a"]["arch"]), weights_dir / cfg["branch_a"]["backbone_file"],
                     quantized=cfg["branch_a"].get("int8", False))
    heads = []
    for f in cfg["branch_a"]["head_files"]:
        h = CosineHead(**cfg["branch_a"]["head"])
        heads.append(load_weights(h, weights_dir / f).to(device).eval())
    b = load_weights(build_branch_b(cfg["branch_b"]["arch"]), weights_dir / cfg["branch_b"]["file"])
    c = load_weights(build_branch_c(cfg["branch_c"]["arch"]), weights_dir / cfg["branch_c"]["file"])
    a, b, c = (m.to(device=device, dtype=dtype).eval() for m in (a, b, c))
    return cfg, a, heads, b, c


@torch.inference_mode()
def ensemble_view_logits(batch_a, batch_bc, a, heads, b, c, device):
    """batch_a [B,6,3,224,224] uint8, batch_bc [B,3,3,384,384] uint8 -> dict of raw per-view logits [B,3]."""
    bsz = batch_a.shape[0]
    amp = torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda")
    with amp:
        fa = a(batch_a.to(device, non_blocking=True).flatten(0, 1)).float().view(bsz, len(A_CROPS), -1)
        va = a_views_from_crops(fa, a.dims)
        la = torch.stack([h(va.flatten(0, 1)).float() for h in heads]).mean(0).view(bsz, 3)
        xbc = batch_bc.to(device, non_blocking=True).flatten(0, 1)
        lb = b(xbc).float().view(bsz, 3)
        lc = c(xbc).float().view(bsz, 3)
    return {"A": la.cpu().numpy(), "B": lb.cpu().numpy(), "C": lc.cpu().numpy()}


def combine(view_logits, cfg):
    """Raw per-view logits -> calibrated, TTA-averaged, weighted ensemble probability [B]."""
    p = 0.0
    for m in ("A", "B", "C"):
        p = p + cfg["weights"][m] * calibrated_prob(view_logits[m], cfg["temperatures"][m])
    return p
