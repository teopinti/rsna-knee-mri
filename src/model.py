"""Multiple-instance models that map the slices of one knee MRI study to 12 logits.

KneeMIL, the default head:

    [N,C,320,320] -> encoder -> [N,F,10,10] -> GridPool(5) -> [N,F,5,5]
                  -> Conv2d(F,256,1) -> 25 tokens of 256 per slice
                  -> + cell / plane / fat-suppression / slice-position codes -> LayerNorm
                  -> optional TokenMixer (self-attention inside each series)
                  -> 12 label queries, masked softmax over all tokens of one study
                  -> per-label pooled vector -> per-label logit

StandardMIL (train.py --head standard) uses one GeM-pooled token per slice, a small
transformer over the tokens of each study and a mean pool instead.

F is 512 for ResNet-18, 2048 for ResNet-50 and RadImageNet ResNet-50, and 1280 for
EfficientNetV2-S; all have stride 32. C = 2*ctx+1 input channels (the slice and ctx z
neighbours on each side). Slices interact only through attention over their tokens, so the
model cannot recover a gap in the sampled slices.

Usage:
    net = KneeMIL(backbone="resnet18.a1_in1k", head_bias=head_bias_from_targets(y_train))
    net = StandardMIL(backbone=V2S, head_bias=head_bias_from_targets(y_train))
    logits = net(imgs, valid, plane, fat, tcode, study_of_img, B, tfrac=tfrac)   # [B, 12]
    net = KneeMIL.from_state_dict(state_dict)               # either head, from a checkpoint

The encoder's BatchNorm layers normalise over the whole micro-batch, so in train mode the
slices in a batch are not independent. Both heads encode only the valid rows: a zero-filled
padding slot is mid-grey in network units (0.0, where black is -1.987) and would change the
batch statistics and waste encoder FLOPs.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

GRID = 5


def resize_input(x, px):
    """Resize [N, C, H, W] slices to px x px on the device (antialiased bilinear).

    Identity when px is 0 or equals the current side. Only the network input is resized: the
    cache stays at 320 px (0.45 mm), so the loader and the mm-scale geometry augmentation do
    not change. train.to_device calls it after degrade_input; infer.py calls it with the run
    manifest's img_px. At 224 px the encoder map is 7x7 and the 5x5 GridPool cells overlap by
    one row.
    """
    if not px or int(x.shape[-1]) == int(px):
        return x
    return F.interpolate(x, size=(int(px), int(px)), mode="bilinear", antialias=True, align_corners=False)
D_MODEL = 256
N_LABELS = 12
N_PLANE, N_FAT = 4, 3
T_CODE_DIM = 16
MASK_FILL = -1e4


def _assign(H: int, G: int, device, dtype) -> torch.Tensor:
    """
    Row-stochastic [G, H] matrix with adaptive-average-pool's exact cell boundaries:
    output cell g averages input rows [floor(g*H/G), ceil((g+1)*H/G)).
    """
    A = torch.zeros(G, H, device=device, dtype=dtype)
    for g in range(G):
        s = (g * H) // G
        e = -(-((g + 1) * H) // G)
        A[g, s:e] = 1.0 / (e - s)
    return A


class GridPool(nn.Module):
    """F.adaptive_avg_pool2d(x, grid) as two matmuls, because the built-in op fails on MPS.

    On MPS, adaptive_avg_pool2d raises RuntimeError when the output size does not divide the
    input size (e.g. 10->3, 7->5). Do not replace this with
    avg_pool2d(kernel=H-(G-1)*s, stride=H//G): it is exact at 10->5, but at 7->5 its cells
    cover only the central 71% of the width and nothing raises. Matches adaptive_avg_pool2d
    to 1.2e-07 max abs error; CPU and MPS give identical results.
    """

    def __init__(self, grid=GRID):
        super().__init__()
        self.grid = grid
        self._cache = {}

    def forward(self, x):
        H, W = x.shape[-2:]
        # Key on the device, not the device type: with one "cuda" entry, a DataParallel
        # replica on cuda:1 would reuse matrices built on cuda:0 and einsum would raise a
        # device mismatch.
        key = (H, W, x.device, x.dtype)
        if key not in self._cache:
            self._cache[key] = (_assign(H, self.grid, x.device, x.dtype),
                                _assign(W, self.grid, x.device, x.dtype))
        Ah, Aw = self._cache[key]
        return torch.einsum("gh,nchw,jw->ncgj", Ah, x, Aw)


#: (medial, lateral) column pairs in FINDINGS order: the four labels that name a side.
#: PF OA is compartment-specific but has no side.
LATERAL_PAIRS = ((2, 3), (4, 5))          # (Medial, Lateral) Meniscus, then OA


def init_cell_bias(n_labels, grid, scale):
    """Initial per-label bias over the grid*grid cells, added to the attention logits.

    Returns [n_labels, grid*grid] (cell = row*grid + col). The bias gives each label a
    25-number path to "attend to this side of the image"; from a zero query the medial and
    lateral labels of a pair start identical and tend to stay so. The pairs in LATERAL_PAIRS
    get opposite left-to-right ramps of size `scale`; all other labels start at zero. The sign
    is arbitrary: preprocess.canonicalise mirrors right knees onto the left convention but
    does not fix the in-plane orientation, so column 0 is not always medial. Training flips a
    wrong sign.
    """
    b = torch.zeros(n_labels, grid * grid)
    col = torch.arange(grid).float()
    ramp = (col - (grid - 1) / 2.0) / ((grid - 1) / 2.0)      # -1 .. +1 across the columns
    ramp = ramp.repeat(grid)                                   # cell = row*grid + col
    for med, lat in LATERAL_PAIRS:
        if med < n_labels and lat < n_labels:
            b[med] = -scale * ramp
            b[lat] = +scale * ramp
    return b


#: Backbone name that selects the RadImageNet ResNet-50 path in build_encoder.
RADIMAGENET_R50 = "radimagenet_resnet50"
#: Official RadImageNet weights (BMEII-AI/RadImageNet, RadImageNet_pytorch.zip, ResNet50.pt,
#: md5 9a7fc4495de86b5b1a7f795490340858).
RADIMAGENET_R50_WEIGHTS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "kaggle", "kaggle_push_encoder", "RadImageNet_ResNet50.pt")   # relative to the repo root, not the cwd
#: The input normalisation from normalise.py (NET_MEAN, NET_STD), copied so that model.py
#: does not depend on the data code.
_NET_MEAN, _NET_STD = 0.449, 0.226


def radimagenet_state_dict(path, in_chans=1):
    """Load the official RadImageNet ResNet-50 checkpoint as a timm `resnet50` state_dict.

    The release wraps torchvision `children()[:9]`, so its keys are `backbone.N`: 0 conv1,
    1 bn1, 4-7 layer1-4 (2 relu, 3 maxpool and 8 avgpool have no tensors). conv1 is adapted
    to `in_chans` by timm's `adapt_input_conv`. One channel sums the filter over its inputs,
    which is exact because RadImageNet was trained on greyscale images saved as three
    identical channels. Three channels keep the released filter (see ContextStem).
    """
    from timm.models import adapt_input_conv
    sd = torch.load(path, map_location="cpu", weights_only=True)
    pos = {"0": "conv1", "1": "bn1", "4": "layer1", "5": "layer2", "6": "layer3", "7": "layer4"}
    out = {f"{pos[k.split('.')[1]]}.{k.split('.', 2)[2]}": v for k, v in sd.items()}
    out["conv1.weight"] = adapt_input_conv(int(in_chans), out["conv1.weight"])
    return out


class InputAffine(nn.Module):
    """x -> scale * x + shift before the encoder, with the constants saved in the state_dict.

    RadImageNet and EfficientNetV2-S expect inputs in [-1, +1]; this pipeline produces
    ImageNet-grey normalisation, about [-1.99, +2.44]. Without the conversion the first
    BatchNorm sees about five times its training variance, and nothing raises. The saved
    buffer `in_norm.affine` is how a loader knows which input convention a checkpoint uses
    (RadImageNet and ImageNet ResNet-50 checkpoints have identical tensor shapes).
    """

    def __init__(self, scale, shift):
        super().__init__()
        self.register_buffer("affine", torch.tensor([float(scale), float(shift)]))

    def forward(self, x):
        return x * self.affine[0].to(x.dtype) + self.affine[1].to(x.dtype)


def radimagenet_affine():
    """ImageNet-grey norm -> [-1, +1]: x_raw = x*STD + MEAN, then 2*x_raw - 1."""
    return InputAffine(2.0 * _NET_STD, 2.0 * _NET_MEAN - 1.0)


#: timm name of EfficientNetV2-S (ImageNet-21k pretrained, ImageNet-1k fine-tuned).
V2S = "tf_efficientnetv2_s.in21k_ft_in1k"


def build_encoder(backbone, pretrained, weights, in_chans, ctx_init="release", affine=None, drop_path=0.0):
    """Build a feature encoder without pooling or classifier. Returns (encoder, InputAffine or None).

    Args:
        backbone: a timm model name, or RADIMAGENET_R50 (timm's resnet50 with the official
            RadImageNet weights; it always gets radimagenet_affine).
        weights: a local weights file, because Kaggle submissions run offline. For a timm
            backbone, an encoder state_dict that already matches `in_chans`; for RadImageNet,
            a replacement for RADIMAGENET_R50_WEIGHTS.
        in_chans: 2*ctx+1, the slice and its z neighbours as channels. Only the stem changes shape.
        affine: whether a timm backbone gets the [-1, +1] input affine. None decides from its
            pretrained_cfg mean ((0.5, 0.5, 0.5) -> yes), which is right at training time.
            Loaders pass the checkpoint's answer (`in_norm.affine` present or not) instead,
            because the pretrained_cfg comes from the serving machine's timm version.
        drop_path: timm's drop_path_rate (stochastic depth). The skip probability rises with
            block depth to about this value (EfficientNetV2-S: 0.195 in the last block at 0.2).
            It has no weights and is off in eval mode, so checkpoints and inference do not
            depend on it. At 0 the encoder has no DropPath layers.
    """
    import timm
    dp = {"drop_path_rate": float(drop_path)} if drop_path else {}
    if backbone == RADIMAGENET_R50:
        # The affine is returned even without pretrained weights, so a trained checkpoint
        # (which has in_norm.affine) loads with strict=True into a model built with pretrained=False.
        enc = timm.create_model("resnet50", pretrained=False, in_chans=in_chans,
                                num_classes=0, global_pool="", **dp)
        if pretrained:
            enc.load_state_dict(radimagenet_state_dict(weights or RADIMAGENET_R50_WEIGHTS, in_chans),
                                strict=True)
        if ctx_init == "centre":
            # After the weights are loaded, so the summed filter is the pretrained one.
            enc.conv1 = ContextStem.from_conv(enc.conv1)
        return enc, radimagenet_affine()
    enc = timm.create_model(backbone, pretrained=bool(pretrained) and not weights,
                            in_chans=in_chans, num_classes=0, global_pool="", **dp)
    if weights:
        enc.load_state_dict(torch.load(weights, map_location="cpu"), strict=True)
    if affine is None:
        affine = tuple(getattr(enc, "pretrained_cfg", {}).get("mean", ())) == (0.5, 0.5, 0.5)
    return enc, (radimagenet_affine() if affine else None)


def backbone_of(sd, nf):
    """(backbone, in_chans) of a checkpoint state_dict; nf is the encoder's feature width."""
    if "enc.conv_stem.weight" in sd:
        return V2S, int(sd["enc.conv_stem.weight"].shape[1])
    in_chans = int(sd["enc.conv1.weight"].shape[1])
    if "in_norm.affine" in sd:
        return RADIMAGENET_R50, in_chans
    if nf == 512:
        return "resnet18.a1_in1k", in_chans
    if nf == 2048:
        return "resnet50", in_chans
    raise ValueError(f"no backbone known with {nf} feature channels")


class ContextStem(nn.Module):
    """conv1 of a 2.5D encoder, split as output = centre(slice z) + side(slices z-1, z+1).

    RadImageNet trained conv1 on three identical grey channels, so on (z-1, z, z+1) the
    released filter is an equal three-slice average, which dilutes thin structures, and
    fine-tuning moves conv1 too little to undo that. `from_conv` puts the summed filter in
    `centre` and zeros in `side`, so at step 0 the layer is exactly the single-slice conv1.
    `side` gets gradient from the first step and is a separate tensor so it can have its own
    learning rate (train.py --lr-ctx).

    Both convolutions share stride and padding and have no bias, so their sum is one
    3-channel conv1 (`merge`). `KneeMIL.from_state_dict` merges a split checkpoint, so
    inference sees an ordinary 3-channel 2.5D model.
    """

    def __init__(self, out_channels=64, kernel_size=7, stride=2, padding=3):
        super().__init__()
        kw = dict(kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.centre = nn.Conv2d(1, out_channels, **kw)
        self.side = nn.Conv2d(2, out_channels, **kw)

    @classmethod
    def from_conv(cls, conv):
        """A 3-channel conv1 -> its centre-initialised split: summed filter on the centre, zeros aside."""
        if conv.in_channels != 3 or conv.bias is not None:
            raise ValueError(f"centre initialisation needs a 3-channel conv1 without bias, got {conv}")
        stem = cls(conv.out_channels, conv.kernel_size, conv.stride, conv.padding)
        with torch.no_grad():
            stem.centre.weight.copy_(conv.weight.sum(1, keepdim=True))
            stem.side.weight.zero_()
        return stem.to(conv.weight.device, conv.weight.dtype)

    def forward(self, x):
        return self.centre(x[:, 1:2]) + self.side(x[:, 0::2])

    @staticmethod
    def merge(centre_w, side_w):
        """[C,1,k,k] and [C,2,k,k] -> the equivalent 3-channel conv1 weight [C,3,k,k]."""
        return torch.cat([side_w[:, :1], centre_w, side_w[:, 1:]], dim=1)


class _TokenAdapter(nn.Module):
    """KneeMIL's per-slice token path, wrapped so that nn.DataParallel replicates only this part.

    DataParallel splits inputs and concatenates outputs along dim 0, but KneeMIL.forward
    returns one row per study and its softmax must see all tokens of a study. `tokens`
    returns [N*G*G, d_model] in image-major order, so splitting the N slices across devices
    gives the single-device result (to float32 rounding, in eval mode). In train mode each
    device's BatchNorm sees only its own shard, so a multi-GPU run trains differently from a
    single-GPU run; nn.SyncBatchNorm would remove that but needs DistributedDataParallel.

    Shares KneeMIL's submodules, so gradients land on the same parameters, but is not a
    registered child, so the state_dict keys do not change.
    """

    def __init__(self, mil):
        super().__init__()
        self.enc = mil.enc
        # None for encoders pretrained on ImageNet normalisation (resnet18, resnet50).
        self.in_norm = getattr(mil, "in_norm", None)
        self.grid_pool = mil.grid_pool
        self.proj = mil.proj
        self.plane = mil.plane
        self.fat = mil.fat
        self.tproj = mil.tproj
        self.ln = mil.ln
        self.cell = mil.cell
        self.d_model = mil.d_model

    def forward(self, imgs, plane, fat, tcode):
        # torch.autocast state is thread-local and nn.DataParallel runs each replica in its
        # own thread, so the caller's autocast does not reach this forward. Without this the
        # replicas run in float32. KneeMIL.tokens sets `_amp` on the main thread and
        # replicate() copies it into every replica.
        amp = bool(getattr(self, "_amp", False))
        dt = getattr(self, "_amp_dtype", torch.float16)
        with torch.autocast(device_type=imgs.device.type, dtype=dt, enabled=amp):
            return self._path(imgs, plane, fat, tcode)

    def _path(self, imgs, plane, fat, tcode):
        if self.in_norm is not None:
            imgs = self.in_norm(imgs)
        f = self.enc(imgs)
        f = self.grid_pool(f)
        f = self.proj(f).flatten(2).transpose(1, 2)               # [N, G*G, d]
        t = (f + self.cell.unsqueeze(0)
             + self.plane(plane).unsqueeze(1)
             + self.fat(fat).unsqueeze(1)
             + self.tproj(tcode).unsqueeze(1))
        return self.ln(t).reshape(-1, self.d_model)



def series_ids(tfrac, study):
    """Per-image series index over a micro-batch, derived from tfrac and the study index.

    `tfrac` is (i + 0.5) / k over the k sampled slices of a series sorted by z, so it rises
    strictly inside a series and restarts at the next; the images of a study are contiguous.
    Image i starts a new series if it is the first image of its study or tfrac[i] <= tfrac[i-1].

    Returns int64 [N] with ids 0..G-1 in order of first appearance.
    """
    new = torch.ones_like(study, dtype=torch.bool)
    new[1:] = (study[1:] != study[:-1]) | (tfrac[1:] <= tfrac[:-1])
    return torch.cumsum(new.long(), 0) - 1


class TokenMixer(nn.Module):
    """Self-attention among the tokens of one series (or study) before the label queries read them.

    The label head scores each token on its own: it can ask "is this a fluid blob" but not
    "is the same blob on the neighbouring slice". This layer adds that relation at the token
    level, without blurring the pixels along z as the 2.5D input does. The default scope is
    the series, because the relation needed is along z.

    Each layer is a pre-norm transformer block: multi-head self-attention with a learned
    relative bias (as in DAS-MIL, discretised), then a 2x MLP, both residual. Per head, the
    bias is a table over seven buckets of |delta tfrac| (bucket 0 is the same slice; the
    adjacent sampled slice falls in bucket 1 at K=32 and in buckets 2-3 at K=12-16) plus a
    same-grid-cell table. The output projections, the last MLP layers and the bias tables
    start at zero, so at step 0 the layer adds exactly 0 and the model output is
    bit-identical to the model without it.
    """
    BOUNDS = (0.0, 0.035, 0.07, 0.14, 0.28, 0.56)      # bucketize(right=False): 0 -> 0, (0,.035] -> 1, ... >.56 -> 6

    def __init__(self, d, n_layers=1, n_heads=4, dropout=0.1, rel_bias=True, scope="series"):
        super().__init__()
        if d % n_heads:
            raise ValueError(f"d_model {d} not divisible by {n_heads} heads")
        self.d, self.h, self.dh = d, n_heads, d // n_heads
        self.dropout, self.rel_bias, self.scope = float(dropout), bool(rel_bias), scope
        self.register_buffer("bounds", torch.tensor(self.BOUNDS), persistent=False)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            blk = nn.ModuleDict(dict(
                ln1=nn.LayerNorm(d), qkv=nn.Linear(d, 3 * d), out=nn.Linear(d, d),
                ln2=nn.LayerNorm(d),
                ff=nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d)),
            ))
            nn.init.zeros_(blk["out"].weight); nn.init.zeros_(blk["out"].bias)
            nn.init.zeros_(blk["ff"][3].weight); nn.init.zeros_(blk["ff"][3].bias)
            blk.t_dist = nn.Parameter(torch.zeros(n_heads, len(self.BOUNDS) + 1))
            blk.t_cell = nn.Parameter(torch.zeros(n_heads, 2))
            self.layers.append(blk)

    def forward(self, tok, group, tfrac, cell):
        """tok [T, d]; group [T] ids 0..G-1, each group contiguous; tfrac, cell [T] -> [T, d]."""
        T, d = tok.shape
        counts = torch.bincount(group)
        G, Tm = counts.numel(), int(counts.max())
        starts = torch.cumsum(counts, 0) - counts
        pos = torch.arange(T, device=tok.device) - starts[group]
        x = tok.new_zeros(G, Tm, d); x[group, pos] = tok
        pad = torch.ones(G, Tm, dtype=torch.bool, device=tok.device); pad[group, pos] = False
        # One float mask: padding at MASK_FILL (never -inf, see KneeMIL._pool), plus the
        # learned relative bias per head. [G, 1, 1, Tm] broadcasts over queries and heads.
        mask = torch.zeros(G, 1, 1, Tm, device=tok.device).masked_fill(pad[:, None, None, :], MASK_FILL)
        if self.rel_bias:
            tf = tok.new_zeros(G, Tm, dtype=torch.float32); tf[group, pos] = tfrac.float()
            cl = torch.zeros(G, Tm, dtype=torch.long, device=tok.device); cl[group, pos] = cell
            bucket = torch.bucketize((tf[:, :, None] - tf[:, None, :]).abs(), self.bounds)   # [G, Tm, Tm] in 0..6
            same = (cl[:, :, None] == cl[:, None, :]).long()
        for blk in self.layers:
            h = blk["ln1"](x)
            q, k, v = blk["qkv"](h).view(G, Tm, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)      # 3 x [G, H, Tm, dh]
            m = mask
            if self.rel_bias:
                bias = blk.t_dist[:, bucket] + blk.t_cell[:, same]                             # [H, G, Tm, Tm]
                m = mask + bias.permute(1, 0, 2, 3)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=m.to(q.dtype),
                                               dropout_p=self.dropout if self.training else 0.0)
            x = x + blk["out"](a.transpose(1, 2).reshape(G, Tm, d))
            x = x + blk["ff"](blk["ln2"](x))
        return x[group, pos]


class _EncoderOps(nn.Module):
    """Encoder freezing shared by KneeMIL and StandardMIL; the subclass sets `self.enc`."""

    def freeze_encoder_stages(self, names):
        """Stop training the named encoder children (e.g. conv1, bn1, layer1, layer2).

        The early stages run on the largest feature maps, so they take most of the
        activation memory and compute, while the deep stages hold most of the parameters.
        On RadImageNet ResNet-50, freezing the stem, layer1 and layer2 roughly halves memory
        and step time and keeps 22 M of 23.5 M encoder parameters trainable.

        `train()` keeps the frozen stages in eval mode. Otherwise each `net.train()` call
        would put their BatchNorm back in train mode, and it would overwrite the pretrained
        running statistics without any error.
        """
        kids = dict(self.enc.named_children())
        bad = [n for n in names if n not in kids]
        if bad:
            raise ValueError(f"no encoder child {bad}; have {list(kids)}")
        for n in names:
            for p in kids[n].parameters():
                p.requires_grad_(False)
        self.__dict__["_frozen_stages"] = list(names)
        self.train(self.training)
        return self

    def freeze_bn_stats(self, on=True):
        """Normalise the encoder with fixed BatchNorm running statistics; all weights still train.

        Only the running mean and variance are held; the BatchNorm affine (gamma, beta) and
        every convolution keep training. Use it when a GPU fits only one study per batch
        (RadImageNet ResNet-50 on a T4): train-mode BatchNorm then normalises over a single
        knee, and small per-layer shifts compound through 53 BatchNorm layers until the
        features are far from the pretrained ones, before any weight update.
        """
        self.__dict__["_bn_stats_frozen"] = bool(on)
        self.train(self.training)
        return self

    def train(self, mode=True):
        """nn.Module.train, but frozen stages and frozen BatchNorm statistics stay in eval mode."""
        super().train(mode)
        kids = dict(self.enc.named_children())
        for n in self.__dict__.get("_frozen_stages", ()):
            kids[n].eval()
        if self.__dict__.get("_bn_stats_frozen", False):
            for m in self.enc.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self


class KneeMIL(_EncoderOps):
    """Multiple-instance model: all slices of a study -> 12 logits by per-label attention pooling.

    Grid 5, not 3: at 320 px over 144 mm the centre cell of a 3x3 grid spans -28.8 to
    +28.8 mm and holds both the medial and the lateral compartment; 5x5 cells (28.8 mm)
    separate them. Six of the twelve labels are compartment-specific. The encoder's receptive
    field is larger than the image, so the grid records where the peak response is; it is not
    a hard window.

    Softmax pooling: the weights sum to 1 for any token count, so the logits do not depend on
    bag size. A `logsumexp - log(K)` pool over the padded length would leave an offset of
    log(K_nom/K_eff), which depends on how many series the scanner protocol produced.

    q starts at zero and w_out does not. With w_out = 0 every gradient upstream of the pooled
    vector would be zero, and AdamW needs about a hundred steps to grow w_out. With q = 0
    attention starts exactly uniform (masked-mean pooling) and all gradients flow except one:
    da/dk = q = 0, so `wk.weight` has zero gradient at step 0.
    """

    def __init__(self, backbone="resnet18.a1_in1k", pretrained=True, weights=None,
                 grid=GRID, d_model=D_MODEL, n_labels=N_LABELS, head_bias=None,
                 cell_bias=False, cell_bias_scale=0.5, in_chans=1,
                 mixer_layers=0, mixer_heads=4, mixer_scope="series", mixer_rel_bias=True,
                 mixer_dropout=0.1, label_heads=1, per_label_values=False, ctx_init="release", affine=None,
                 drop_path=0.0):
        super().__init__()
        if ctx_init not in ("release", "centre"):
            raise ValueError(f"ctx_init must be 'release' or 'centre', got {ctx_init!r}")
        if ctx_init == "centre" and (backbone != RADIMAGENET_R50 or int(in_chans) != 3):
            raise ValueError("ctx_init='centre' needs the RadImageNet backbone and 3 input channels "
                             f"(slice context 1); got backbone {backbone!r}, in_chans {in_chans}")
        # See build_encoder for backbone, weights, in_chans, affine and drop_path.
        self.enc, in_norm = build_encoder(backbone, pretrained, weights, in_chans, ctx_init, affine, drop_path)
        if in_norm is not None:
            self.in_norm = in_norm
        self.backbone = backbone
        self.in_chans = int(in_chans)
        c = getattr(self.enc, "num_features", 512)
        self.grid_pool = GridPool(grid)
        self.proj = nn.Conv2d(c, d_model, 1)

        self.cell = nn.Parameter(torch.randn(grid * grid, d_model) * 0.02)
        self.plane = nn.Embedding(N_PLANE, d_model)
        self.fat = nn.Embedding(N_FAT, d_model)
        self.tproj = nn.Linear(T_CODE_DIM, d_model)
        self.ln = nn.LayerNorm(d_model)
        # Optional head modules. With all of them off the state_dict has no extra keys, so
        # checkpoints without them still load with strict=True.
        if d_model % label_heads:
            raise ValueError(f"d_model {d_model} not divisible by {label_heads} label heads")
        self.label_heads = int(label_heads)
        self.mixer = (TokenMixer(d_model, mixer_layers, mixer_heads, mixer_dropout, mixer_rel_bias, mixer_scope)
                      if mixer_layers else None)
        # Per-label value paths: v_l = wv(tok) + tok @ v_delta[l]^T, so each label can read a
        # different function of the tokens instead of one shared value space. v_delta starts
        # at zero, so the model is unchanged at step 0.
        if per_label_values:
            self.v_delta = nn.Parameter(torch.zeros(n_labels, d_model, d_model))
        # Saved in the checkpoint so from_state_dict can rebuild the same head; the field
        # order must match from_state_dict.
        if mixer_layers or label_heads > 1 or per_label_values:
            self.register_buffer("head_cfg", torch.tensor([
                int(mixer_layers), int(mixer_heads), int(bool(mixer_rel_bias)),
                {"series": 0, "study": 1}[mixer_scope], int(label_heads), int(bool(per_label_values))]))

        self.q = nn.Parameter(torch.zeros(n_labels, d_model))     # zero-init: see the class docstring
        # Optional and off by default, so the state_dict keys do not change. See
        # init_cell_bias for the initial values.
        if cell_bias:
            self.cell_bias = nn.Parameter(init_cell_bias(n_labels, grid, cell_bias_scale))
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.w_out = nn.Parameter(torch.empty(n_labels, d_model))
        nn.init.kaiming_uniform_(self.w_out, a=math.sqrt(5))
        with torch.no_grad():
            self.w_out.mul_(0.1)
        self.b = nn.Parameter(torch.zeros(n_labels))
        if head_bias is not None:
            with torch.no_grad():
                self.b.copy_(torch.as_tensor(head_bias, dtype=torch.float32))

        self.grid, self.d_model, self.n_labels = grid, d_model, n_labels
        # Kept in __dict__, not registered as submodules, so they add no state_dict keys.
        # _tok shares this module's parameters.
        self.__dict__["_tok"] = _TokenAdapter(self)
        self.__dict__["_dp"] = None

    def data_parallel(self, device_ids):
        """Replicate the token path across `device_ids`; None or a single id returns to one device.

        Attention, pooling and the head stay on device_ids[0], where they cost about 1/20,000
        of the FLOPs. The wrapper is stored outside the module registry, so state_dict() does
        not change.
        """
        ids = list(device_ids) if device_ids else []
        self.__dict__["_dp"] = (nn.DataParallel(self.__dict__["_tok"], device_ids=ids)
                                if len(ids) > 1 else None)
        return self

    def tokens(self, imgs, plane, fat, tcode):
        """[N, C, H, W] slices -> [N*G*G, d_model] tokens in image-major order."""
        tok = self.__dict__["_tok"]
        dp = self.__dict__.get("_dp")
        # With fewer images than devices one device gets no rows, and BatchNorm raises on an
        # empty batch, so run on one device instead.
        if dp is not None and imgs.shape[0] >= len(dp.device_ids):
            # Read the caller's autocast state on the main thread; replicate() copies
            # __dict__, so every replica sees it.
            tok._amp = torch.is_autocast_enabled("cuda")
            tok._amp_dtype = torch.get_autocast_dtype("cuda")
            return dp(imgs, plane, fat, tcode)
        # One device: the caller's autocast already covers this call, so skip the wrapper.
        return tok._path(imgs, plane, fat, tcode)

    @classmethod
    def from_state_dict(cls, sd, **kw):
        """Build the model that a checkpoint describes and load it with strict=True.

        Every loader (infer.py, scripts/strip_checkpoint.py, analysis/attention_maps.py) uses
        this for both heads, so a new backbone or option changes one place. A wrong guess that
        still loads would run silently on the wrong input scale. The checkpoint keys decide:

          head            `gem.p` present -> StandardMIL.from_state_dict
          backbone        `enc.conv_stem.weight` present -> EfficientNetV2-S; else
                          `in_norm.affine` present -> RadImageNet ResNet-50; else
                          proj.weight input channels 512 -> resnet18, 2048 -> resnet50
          input affine    `in_norm.affine` present
          input channels  the stem convolution's input channels: 1 = single slice, 3 = z context 1
          cell bias       `cell_bias` present
          head options    `head_cfg` present -> mixer layers/heads/rel-bias/scope, label
                          heads, per-label values
          split stem      `enc.conv1.centre.weight` present -> merged into one 3-channel
                          conv1 (ContextStem.merge)

        Extra keyword arguments go to the constructor.
        """
        if "gem.p" in sd:
            return StandardMIL.from_state_dict(sd, **kw)
        if "enc.conv1.centre.weight" in sd:
            sd = dict(sd)
            sd["enc.conv1.weight"] = ContextStem.merge(sd.pop("enc.conv1.centre.weight"),
                                                       sd.pop("enc.conv1.side.weight"))
        backbone, in_chans = backbone_of(sd, int(sd["proj.weight"].shape[1]))
        hv2 = {}
        if "head_cfg" in sd:
            c = [int(x) for x in sd["head_cfg"].tolist()]
            hv2 = dict(mixer_layers=c[0], mixer_heads=c[1], mixer_rel_bias=bool(c[2]),
                       mixer_scope=("series", "study")[c[3]], label_heads=c[4], per_label_values=bool(c[5]))
        net = cls(backbone=backbone, pretrained=False, cell_bias="cell_bias" in sd,
                  in_chans=in_chans, affine="in_norm.affine" in sd, **hv2, **kw)
        net.load_state_dict(sd, strict=True)
        return net

    @property
    def has_cell_bias(self):
        """Read from the parameter itself, so a model and its checkpoint cannot disagree."""
        return "cell_bias" in self._parameters

    def _scores(self, k, n_tok):
        """Attention logits [L, H, n_tok], shared by `forward` and `attention`.

        Tokens are image-major: token t belongs to slice t // (G*G) and grid cell t % (G*G).
        H is `label_heads`; with H = 1 the head dimension is d_model and this is plain
        single-head attention. The cell bias is added to every head.
        """
        L, H = self.n_labels, self.label_heads
        dh = self.d_model // H
        q = self.q.float().view(L, H, dh)
        kk = k.view(-1, H, dh)
        a = torch.einsum("lhd,nhd->lhn", q, kk) / math.sqrt(dh)
        cb = self._cell_scores(n_tok, a.device)
        return a if cb is None else a + cb.unsqueeze(1)

    def _cell_scores(self, n_tok, device):
        """The cell-bias term of the attention logits, [L, n_tok], or None when it is off.

        Separate from `_scores` because the step-0 check needs it alone: at q = 0 the whole
        logit is this term, so the expected softmax is known exactly."""
        if not self.has_cell_bias:
            return None
        g2 = self.grid * self.grid
        cell = torch.arange(n_tok, device=device) % g2
        return self.cell_bias.float()[:, cell]

    def _mix(self, tok, study_img, tfrac):
        """The token mixer, when present, on the tokens of the kept images."""
        if self.mixer is None:
            return tok
        if tfrac is None:
            raise ValueError("this model has a token mixer and needs tfrac (pass tfrac=batch['tfrac'])")
        g2 = self.grid * self.grid
        group_img = series_ids(tfrac, study_img) if self.mixer.scope == "series" else study_img
        cell = torch.arange(tok.shape[0], device=tok.device) % g2
        return self.mixer(tok, group_img.repeat_interleave(g2), tfrac.repeat_interleave(g2), cell)

    def _pool(self, tok, study, B, return_attn=False, attn_out=None, weights_only=False):
        """Tokens -> logits; the pooling code that `forward` and `attention` share.

        Per study: a masked softmax per label and head over that study's tokens, the pooled
        values of all heads concatenated, then one linear read per label. The weights that
        are returned, logged and checked are the mean over heads (each head's row sums to 1).

        Returns (logits [B, L], weights); with return_attn, (logits, max step-0 attention
        deviation, weights); with weights_only, only the per-study weights.
        """
        L, H = self.n_labels, self.label_heads
        dh = self.d_model // H
        n = tok.shape[0]
        # Attention in float32 even under autocast: the softmax runs over up to 4,000 tokens,
        # and an fp16 denominator would break the exact bag-size normalisation.
        k = self.wk(tok).float()
        v = self.wv(tok).float()
        v_lab = None
        if "v_delta" in self._parameters:
            v_lab = v.unsqueeze(0) + torch.einsum("nd,led->lne", tok.float(), self.v_delta.float())  # [L, n, d]
        a = self._scores(k, n)                                     # [L, H, n]
        out, wts, dev = [], [], torch.zeros((), device=a.device)
        for b in range(B):
            m = (study == b)
            if not bool(m.any()):
                # A study with no readable series gets the prior (the bias b). A softmax over
                # an all-masked row would be uniform and pool every other study's tokens.
                out.append(self.b.float().clone())
                wts.append(torch.zeros(L, 0, device=a.device))
                continue
            # MASK_FILL is -1e4, not -inf: on MPS in fp16 an all -inf row gives NaN, while an
            # all -1e4 row stays finite. A masked weight next to a real one is exactly 0.0,
            # so the result does not depend on how many tokens are masked.
            wgt = torch.softmax(a.masked_fill(~m[None, None, :], MASK_FILL), dim=-1)   # [L, H, n]
            w_eff = wgt[:, 0] if H == 1 else wgt.mean(1)                             # [L, n]
            if attn_out is not None:
                attn_out.append(w_eff[:, m].detach())
            wts.append(w_eff[:, m])
            if return_attn:
                # Step-0 check: with q = 0 the logits are the cell bias alone (zero when it is
                # off), so every head's weights must equal softmax(cell bias), or exactly 1/n
                # over the study's n tokens. Only meaningful at step 0.
                nb = int(m.sum())
                cb = self._cell_scores(n, a.device)
                ref = (1.0 / nb if cb is None else torch.softmax(cb[:, m], dim=-1))
                dev = torch.maximum(dev, (w_eff[:, m] - ref).abs().max())
            if weights_only:
                continue
            if H == 1 and v_lab is None:
                pooled = wgt[:, 0] @ v                                       # [L, d], single head
            elif v_lab is None:
                pooled = torch.einsum("lhn,nhd->lhd", wgt, v.view(n, H, dh)).reshape(L, -1)
            else:
                pooled = torch.einsum("lhn,lnhd->lhd", wgt, v_lab.view(L, n, H, dh)).reshape(L, -1)
            out.append((self.w_out.float() * pooled).sum(-1) + self.b.float())
        if weights_only:
            return wts
        logits = torch.stack(out)                                  # [B, L]
        return (logits, float(dev.detach()), wts) if return_attn else (logits, wts)

    @torch.no_grad()
    def attention(self, imgs, valid, plane, fat, tcode, study_of_img, B, tfrac=None):
        """The pooling weights per study (a list of B tensors [12, n_tok_b]) and the kept rows.

        Each row sums to 1 over the study's tokens. Token t of a study maps to slice t // 25
        of that study's valid slices and to grid cell t % 25, at (row, col) = divmod(cell, 5).
        With several label heads a row is the head mean. Uses the same code as `forward`
        (`_pool`). The kept row indices tell the caller which of its slices were encoded,
        because padding rows are dropped before the encoder.
        """
        keep = valid.nonzero(as_tuple=True)[0]
        tok = self.tokens(imgs[keep], plane[keep], fat[keep], tcode[keep])
        study_img = study_of_img[keep]
        tok = self._mix(tok, study_img, None if tfrac is None else tfrac[keep])
        study = study_img.repeat_interleave(self.grid * self.grid)
        return self._pool(tok, study, B, weights_only=True), keep

    def forward(self, imgs, valid, plane, fat, tcode, study_of_img, B,
                return_attn=False, attn_out=None, tfrac=None):
        """Logits [B, 12] for the B studies in a micro-batch.

        Args:
            imgs: [N, C, H, W] slices of all studies, padded; valid [N] is False on padding.
            plane, fat: [N] int ids; tcode: [N, 16] slice-position code.
            study_of_img: [N] study index 0..B-1 of each slice.
            return_attn: also return the max deviation from the expected step-0 attention.
            attn_out: if a list, receives the per-study attention weights.
            tfrac: [N] slice position in its series; required when the model has a mixer.
        """
        # Only the valid rows reach the encoder, so padding never enters the BatchNorm
        # statistics, costs no convolution and adds no token.
        keep = valid.nonzero(as_tuple=True)[0]
        imgs, plane, fat, tcode = imgs[keep], plane[keep], fat[keep], tcode[keep]
        study_of_img = study_of_img[keep]
        tok = self.tokens(imgs, plane, fat, tcode)
        tok = self._mix(tok, study_of_img, None if tfrac is None else tfrac[keep])
        study = study_of_img.repeat_interleave(self.grid * self.grid)
        res = self._pool(tok, study, B, return_attn=return_attn, attn_out=attn_out)
        return (res[0], res[1]) if return_attn else res[0]

class GeM(nn.Module):
    """Generalised-mean pooling over H and W with a learned exponent p: [N, F, H, W] -> [N, F] float32."""

    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(float(p)))
        self.eps = eps

    def forward(self, x):
        x = x.float().clamp(min=self.eps).pow(self.p)
        return x.mean((-2, -1)).pow(1.0 / self.p)


class _PostNormBlock(nn.Module):
    """Post-norm transformer layer (self-attention, then a ReLU MLP); key_bias masks padding keys."""

    def __init__(self, d, n_heads, ff):
        super().__init__()
        self.n_heads = n_heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln1 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Linear(ff, d))
        self.ln2 = nn.LayerNorm(d)

    def forward(self, x, key_bias):
        B, T, d = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, d // self.n_heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=key_bias)
        x = self.ln1(x + self.out(a.transpose(1, 2).reshape(B, T, d)))
        return self.ln2(x + self.ff(x))


class _SlicePath(nn.Module):
    """StandardMIL's per-slice token path, for nn.DataParallel; see _TokenAdapter for the design."""

    def __init__(self, net):
        super().__init__()
        self.enc = net.enc
        self.in_norm = getattr(net, "in_norm", None)
        self.gem, self.slice_proj, self.stype, self.tproj = net.gem, net.slice_proj, net.stype, net.tproj

    def forward(self, imgs, plane, fat, tcode):
        # Re-enter the caller's autocast in each replica thread (see _TokenAdapter.forward).
        amp = bool(getattr(self, "_amp", False))
        dt = getattr(self, "_amp_dtype", torch.float16)
        with torch.autocast(device_type=imgs.device.type, dtype=dt, enabled=amp):
            return self.run(imgs, plane, fat, tcode)

    def run(self, imgs, plane, fat, tcode):
        if self.in_norm is not None:
            imgs = self.in_norm(imgs)
        f = self.enc(imgs)
        with torch.autocast(device_type=imgs.device.type, enabled=False):
            return (self.slice_proj(self.gem(f)) + self.stype(plane * N_FAT + fat)
                    + self.tproj(tcode.float()))


class StandardMIL(_EncoderOps):
    """A simpler study head: one token per slice, a transformer over each study, a mean pool.

        [N,C,H,W] -> encoder -> GeM -> Linear(F, d_model) + series-type and slice-position codes
                  -> n_layers post-norm blocks over the tokens of one study (padding masked)
                  -> masked mean -> dropout -> fc -> 12 logits

    Everything after the encoder runs in float32. fc starts at fc_init_scale times its default
    weights, so the first logits are close to head_bias.
    """

    def __init__(self, backbone=V2S, pretrained=True, weights=None, d_model=D_MODEL, n_labels=N_LABELS,
                 head_bias=None, in_chans=1, n_layers=2, n_heads=8, ff=512, dropout=0.2, gem_p=3.0,
                 fc_init_scale=0.01, affine=None, drop_path=0.0):
        super().__init__()
        self.enc, in_norm = build_encoder(backbone, pretrained, weights, in_chans, affine=affine, drop_path=drop_path)
        if in_norm is not None:
            self.in_norm = in_norm
        self.backbone, self.in_chans = backbone, int(in_chans)
        self.d_model, self.n_labels = d_model, n_labels
        self.gem = GeM(gem_p)
        self.slice_proj = nn.Linear(self.enc.num_features, d_model)
        self.stype = nn.Embedding(N_PLANE * N_FAT, d_model)
        nn.init.normal_(self.stype.weight, std=0.02)
        self.tproj = nn.Linear(T_CODE_DIM, d_model)
        self.blocks = nn.ModuleList([_PostNormBlock(d_model, n_heads, ff) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, n_labels)
        with torch.no_grad():
            self.fc.weight.mul_(fc_init_scale)
            if head_bias is not None:
                self.fc.bias.copy_(torch.as_tensor(head_bias, dtype=torch.float32))
        # Not registered, so no extra state_dict keys; _path shares this module's parameters.
        self.__dict__["_path"] = _SlicePath(self)
        self.__dict__["_dp"] = None

    @classmethod
    def from_state_dict(cls, sd, **kw):
        """Rebuild from a checkpoint and load it with strict=True; KneeMIL.from_state_dict calls this.

        The backbone, in_chans, n_layers and ff come from the keys. n_heads does not change any
        tensor shape, so the checkpoint cannot record it: it must be the constructor default.
        """
        backbone, in_chans = backbone_of(sd, int(sd["slice_proj.weight"].shape[1]))
        n_layers = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
        ff = int(sd["blocks.0.ff.0.weight"].shape[0])
        net = cls(backbone=backbone, pretrained=False, in_chans=in_chans, n_layers=n_layers, ff=ff,
                  affine="in_norm.affine" in sd, **kw)
        net.load_state_dict(sd, strict=True)
        return net

    def data_parallel(self, device_ids):
        """Replicate the per-slice path across `device_ids`, as KneeMIL.data_parallel does."""
        ids = list(device_ids) if device_ids else []
        self.__dict__["_dp"] = (nn.DataParallel(self.__dict__["_path"], device_ids=ids)
                                if len(ids) > 1 else None)
        return self

    def tokens(self, imgs, plane, fat, tcode):
        """[N, C, H, W] slices -> [N, d_model], one token per slice (see KneeMIL.tokens)."""
        path, dp = self.__dict__["_path"], self.__dict__.get("_dp")
        if dp is not None and imgs.shape[0] >= len(dp.device_ids):
            path._amp = torch.is_autocast_enabled("cuda")
            path._amp_dtype = torch.get_autocast_dtype("cuda")
            return dp(imgs, plane, fat, tcode)
        return path.run(imgs, plane, fat, tcode)

    def _head(self, tok, study, B):
        """Tokens [n, d] and their study ids -> logits [B, 12].

        Packs the tokens into a padded [B, t_max, d] batch. A study with no tokens pools to
        zero, so its logits are the fc bias (the prior).
        """
        n, d = tok.shape
        order = torch.argsort(study, stable=True)
        tok, study = tok[order], study[order]
        counts = torch.bincount(study, minlength=B)
        t_max = max(int(counts.max()), 1) if n else 1
        pos = torch.arange(n, device=tok.device) - (torch.cumsum(counts, 0) - counts)[study]
        x = tok.new_zeros(B, t_max, d)
        x[study, pos] = tok
        keep = torch.zeros(B, t_max, dtype=torch.bool, device=tok.device)
        keep[study, pos] = True
        key_bias = torch.zeros(B, 1, 1, t_max, device=tok.device).masked_fill(~keep[:, None, None, :], MASK_FILL)
        for blk in self.blocks:
            x = blk(x, key_bias)
        pooled = (x * keep[..., None]).sum(1) / counts.clamp_min(1)[:, None]
        return self.fc(self.drop(pooled))

    def forward(self, imgs, valid, plane, fat, tcode, study_of_img, B,
                return_attn=False, attn_out=None, tfrac=None):
        """Logits [B, 12]; the arguments are KneeMIL.forward's.

        tfrac is unused. return_attn adds a step-0 deviation of 0.0, and attn_out raises,
        because this head has no label attention.
        """
        if attn_out is not None:
            raise ValueError("StandardMIL has no label attention to log")
        keep = valid.nonzero(as_tuple=True)[0]
        tok = self.tokens(imgs[keep], plane[keep], fat[keep], tcode[keep])
        with torch.autocast(device_type=tok.device.type, enabled=False):
            logits = self._head(tok.float(), study_of_img[keep], B)
        return (logits, 0.0) if return_attn else logits


def head_bias_from_targets(y_soft) -> torch.Tensor:
    """Initial head bias per label: logit of the mean soft target over the fold's training split.

    Under BCE with soft targets the loss-minimising constant satisfies sigmoid(z) = mean(t).
    The soft mean can differ a lot from the binarised positive rate (Synovitis 0.32 against
    0.13, 1.17 logits apart), so the binarised rate would start the head far from its optimum.
    """
    import numpy as np
    p = np.clip(np.asarray(y_soft, dtype=np.float64).mean(0), 1e-6, 1 - 1e-6)
    return torch.as_tensor(np.log(p / (1 - p)), dtype=torch.float32)
