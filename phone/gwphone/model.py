"""Self-contained PyTorch definition of the front-camera Stage A model, single frame, batch 1.

Parameter names equal the training checkpoint's, so it loads with strict=True. Mirrors upstream GaussianWorld
(commit b43629e) + front/front_lib.py with the configuration of config_front_cached.py:
ResNet-50 -> FPN(4 levels, 128 ch) -> 3800 anchors -> 4 x [deformable, ffn, norm, spconv(3 convs), refine] -> splat head.
Only inference with fill_num = -1 (no temporal memory) is implemented: that is all Stage A uses."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from . import ops
from .geometry import GRID, PC_MIN, PC_MAX, VOXEL, SCALE_RANGE, SCALE_MULTIPLIER

NUM_ANCHOR, ANCHOR_DIM, DIM = 3800, 29, 128
NUM_LEVELS, NUM_GROUPS, NUM_PTS = 4, 4, 13
SEM_DIM = 18
OP_ORDER = ["deformable", "ffn", "norm", "spconv", "refine"] * 4
RETURN_REFINE = (2, 3)
FIX_SCALE = ((0, 0, 0), (0.45, 0, 0), (-0.45, 0, 0), (0, 0.45, 0), (0, -0.45, 0), (0, 0, 0.45), (0, 0, -0.45))


def linear_relu_ln(in_loops, out_loops, in_dim):
    layers = []
    for _ in range(out_loops):
        for _ in range(in_loops):
            layers += [nn.Linear(in_dim, DIM), nn.ReLU()]
            in_dim = DIM
        layers.append(nn.LayerNorm(DIM))
    return layers


class ResNet50(nn.Module):
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet50()
        for n in ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4"):
            setattr(self, n, getattr(r, n))

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c3, c4, c5


class _Conv(nn.Module):
    def __init__(self, i, o, k, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(i, o, k, stride, k // 2)

    def forward(self, x):
        return self.conv(x)


class FPN(nn.Module):
    """mmdet FPN(start_level=1, num_outs=4, add_extra_convs='on_output'): the single extra level has no ReLU before it."""
    def __init__(self):
        super().__init__()
        self.lateral_convs = nn.ModuleList([_Conv(c, DIM, 1) for c in (512, 1024, 2048)])
        self.fpn_convs = nn.ModuleList([_Conv(DIM, DIM, 3) for _ in range(3)] + [_Conv(DIM, DIM, 3, 2)])

    def forward(self, feats):
        lat = [conv(f) for conv, f in zip(self.lateral_convs, feats)]
        for i in (2, 1):
            lat[i - 1] = lat[i - 1] + F.interpolate(lat[i], size=lat[i - 1].shape[2:], mode="nearest")
        outs = [self.fpn_convs[i](lat[i]) for i in range(3)]
        outs.append(self.fpn_convs[3](outs[-1]))
        return outs


class Lifter(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(NUM_ANCHOR, ANCHOR_DIM))


class AnchorEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        emb = lambda i: nn.Sequential(*linear_relu_ln(1, 2, i))
        self.xyz_fc = emb(3)
        self.scale_fc = emb(3)
        self.rot_fc = emb(4)
        self.opacity_fc = emb(1)
        self.semantics_fc = emb(SEM_DIM)
        self.output_fc = emb(DIM)

    def forward(self, a):
        x = (self.xyz_fc(a[..., :3]) + self.scale_fc(a[..., 3:6]) + self.rot_fc(a[..., 6:10])
             + self.opacity_fc(a[..., 10:11]) + self.semantics_fc(a[..., 11:11 + SEM_DIM]))
        return self.output_fc(x)


class KeyPoints(nn.Module):
    def __init__(self):
        super().__init__()
        self.learnable_fc = nn.Linear(DIM, 6 * 3)
        self.register_buffer("fix_scale", torch.tensor(FIX_SCALE, dtype=torch.float32), persistent=False)

    def forward(self, anchor, feature):
        """anchor (N,29), feature (N,128) -> 3-D sampling points (N,13,3) in the lidar frame."""
        N = anchor.shape[0]
        learn = (ops.safe_sigmoid(self.learnable_fc(feature).reshape(N, 6, 3)) * 2 - 1) * 5.0
        scale = torch.cat([self.fix_scale[None].expand(N, -1, -1), learn], 1)
        s = SCALE_RANGE[0] + (SCALE_RANGE[1] - SCALE_RANGE[0]) * ops.safe_sigmoid(anchor[:, None, 3:6])
        pts = scale * s
        R = ops.rotation_matrix(anchor[:, 6:10]).transpose(-1, -2)
        pts = torch.matmul(R[:, None], pts[..., None]).squeeze(-1)
        u = ops.safe_sigmoid(anchor[:, :3])
        lo = u.new_tensor(PC_MIN)
        hi = u.new_tensor(PC_MAX)
        return pts + (u * (hi - lo) + lo)[:, None]


class DeformableAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.kps_generator = KeyPoints()
        self.output_proj = nn.Linear(DIM, DIM)
        self.camera_encoder = nn.Sequential(*linear_relu_ln(1, 2, 12))
        self.weights_fc = nn.Linear(DIM, NUM_GROUPS * NUM_LEVELS * NUM_PTS)

    def prepare(self, feature, anchor, anchor_embed, proj, image_wh):
        """Everything before the sampling: sampling points (N,13,2) and attention weights (N,13,4,4)."""
        N = feature.shape[0]
        key = self.kps_generator(anchor, feature)                                   # N,13,3
        q = feature + anchor_embed + self.camera_encoder(proj[:3].reshape(1, 12))
        w = self.weights_fc(q).reshape(N, NUM_LEVELS, NUM_PTS, NUM_GROUPS).permute(0, 2, 1, 3)
        p = torch.matmul(key, proj[:3, :3].T) + proj[:3, 3]
        depth = p[..., 2]
        uv = p[..., :2] / torch.clamp(p[..., 2:3], min=1e-5) / image_wh
        mask = (depth > 1e-5) & (uv[..., 0] > 0) & (uv[..., 0] < 1) & (uv[..., 1] > 0) & (uv[..., 1] < 1)
        mask = mask[..., None, None]                                                # N,13,1,1
        miss = ~mask.any(dim=1, keepdim=True)                                       # no point of this anchor is visible
        w = torch.where(mask, w, torch.full_like(w, float("-inf")))
        w = torch.where(miss.expand_as(w), torch.zeros_like(w), w)
        w = w.flatten(1, 2).softmax(dim=1).unflatten(1, (NUM_PTS, NUM_LEVELS))
        return uv, w

    def finish(self, sampled, feature):
        """sampled (N,13,128) -> residual 'cat' output (N,256)."""
        return torch.cat([self.output_proj(sampled.sum(dim=1)), feature], -1)

    def forward(self, feature, anchor, anchor_embed, feats, proj, image_wh):
        uv, w = self.prepare(feature, anchor, anchor_embed, proj, image_wh)
        return self.finish(ops.deformable_aggregation(feats, uv, w), feature)


class FFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre_norm = nn.LayerNorm(2 * DIM)
        self.layers = nn.Sequential(nn.Sequential(nn.Linear(2 * DIM, 4 * DIM), nn.ReLU()), nn.Linear(4 * DIM, DIM))
        self.identity_fc = nn.Linear(2 * DIM, DIM)

    def forward(self, x):
        x = self.pre_norm(x)
        return self.identity_fc(x) + self.layers(x)


class SubMConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(DIM, 5, 5, 5, DIM))
        self.bias = nn.Parameter(torch.zeros(DIM))


class SparseConvBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(3):
            self.layers.extend([SubMConv(), nn.LayerNorm(DIM), nn.ReLU()])
        self.output_proj = nn.Linear(DIM, DIM)

    @staticmethod
    def voxel_coords(anchor):
        u = ops.safe_sigmoid(anchor[:, :3])
        lo = u.new_tensor(PC_MIN)
        hi = u.new_tensor(PC_MAX)
        xyz = u * (hi - lo) + lo
        return ((xyz - lo) / u.new_tensor([VOXEL] * 3)).to(torch.int32)

    def forward(self, x, anchor, winners=None):
        """winners: optional list of 3 (N,) tensors (one hash winner per convolution, from a CUDA dump)."""
        coords = self.voxel_coords(anchor)
        h = None
        for k in range(3):
            if h is None or winners is not None:
                h = ops.VoxelHash(coords, winner=None if winners is None else winners[k])
            conv = self.layers[3 * k]
            x = ops.subm_conv3d(x, conv.weight, conv.bias, h)
            x = self.layers[3 * k + 2](self.layers[3 * k + 1](x))
        return self.output_proj(x)


class Scale(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(n))

    def forward(self, x):
        return x * self.scale


class Refine(nn.Module):
    def __init__(self):
        super().__init__()
        self.output_layers = nn.Sequential(*linear_relu_ln(2, 2, 2 * DIM), nn.Linear(DIM, ANCHOR_DIM), Scale(ANCHOR_DIM))

    def forward(self, feature, anchor, anchor_embed):
        o = self.output_layers(torch.cat([feature, anchor_embed], -1))
        unit = o.new_tensor([4.0, 4.0, 1.0])
        lo = o.new_tensor(PC_MIN)
        hi = o.new_tensor(PC_MAX)
        d_xyz = (2 * ops.safe_sigmoid(o[..., :3]) - 1) * unit
        d_rot = F.normalize(o[..., 6:10] + o.new_tensor([1e-5, 0, 0, 0]), dim=-1)
        xyz = ops.safe_sigmoid(anchor[..., :3]) * (hi - lo) + lo + d_xyz
        xyz = ops.safe_inverse_sigmoid_range(xyz, lo, hi)
        scale = anchor[..., 3:6] + o[..., 3:6]
        aw, ax, ay, az = anchor[..., 6:10].unbind(-1)
        bw, bx, by, bz = d_rot.unbind(-1)
        rot = torch.stack([bw * aw - bx * ax - by * ay - bz * az,
                           bw * ax + bx * aw + by * az - bz * ay,
                           bw * ay + by * aw - bx * az + bz * ax,
                           bw * az + bz * aw + bx * ay - by * ax], -1)
        rot = F.normalize(rot, dim=-1)
        return torch.cat([xyz, scale, rot, anchor[..., 10:] + o[..., 10:]], -1)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor_encoder = AnchorEncoder()
        make = {"deformable": DeformableAttention, "ffn": FFN, "norm": lambda: nn.LayerNorm(DIM),
                "spconv": SparseConvBlock, "refine": Refine}
        self.layers = nn.ModuleList([make[op]() for op in OP_ORDER])

    def forward(self, anchor, feats, proj, image_wh, winners=None, trace=None):
        embed = self.anchor_encoder(anchor)
        x = embed
        predictions, n_refine, n_sp = [], 0, 0
        for i, op in enumerate(OP_ORDER):
            layer = self.layers[i]
            if op == "deformable":
                x = layer(x, anchor, embed, feats, proj, image_wh)
            elif op in ("ffn", "norm"):
                x = layer(x)
            elif op == "spconv":
                w = None if winners is None else winners[3 * n_sp: 3 * n_sp + 3]
                x = layer(x, anchor, w)
                n_sp += 1
            else:
                anchor = layer(x, anchor, embed)
                if n_refine in RETURN_REFINE:
                    predictions.append(anchor)
                n_refine += 1
            if trace is not None:
                trace[f"enc{i:02d}_{op}"] = anchor if op == "refine" else x
            if op == "refine" and i != len(OP_ORDER) - 1:
                embed = self.anchor_encoder(anchor)
                x = x + embed
        return predictions


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.empty_scalar = nn.Parameter(torch.ones(1) * 10)
        self.register_buffer("empty_mean", torch.tensor([0.0, 0.0, -1.0])[None, None])
        self.register_buffer("empty_scale", torch.tensor([1000, 1000, 1000])[None, None])
        self.register_buffer("empty_rot", torch.tensor([1.0, 0, 0, 0])[None, None])
        self.register_buffer("empty_sem", torch.zeros(1, 1, SEM_DIM))
        self.register_buffer("empty_opa", torch.ones(1, 1, 1))
        self.register_buffer("gt_xyz", torch.zeros(1, *GRID, 3))
        self.aggregator = nn.Module()
        self.aggregator.register_buffer("pc_min", torch.tensor(PC_MIN, dtype=torch.float32)[None])

    def gaussians(self, anchor):
        """anchor (N,29) -> dict of the N+1 Gaussians (the last one is the learned 'empty' Gaussian)."""
        u = ops.safe_sigmoid(anchor[:, :3])
        lo = u.new_tensor(PC_MIN)
        hi = u.new_tensor(PC_MAX)
        means = u * (hi - lo) + lo
        scales = SCALE_RANGE[0] + (SCALE_RANGE[1] - SCALE_RANGE[0]) * ops.safe_sigmoid(anchor[:, 3:6])
        rot = anchor[:, 6:10]
        opa = ops.safe_sigmoid(anchor[:, 10:11])
        sem = F.softplus(anchor[:, 11:11 + SEM_DIM - 1])
        sem = torch.cat([sem, torch.zeros_like(sem[:, :1])], -1)
        empty_sem = self.empty_sem[0].clone()
        empty_sem[:, 17] += self.empty_scalar
        means = torch.cat([means, self.empty_mean[0]], 0)
        scales = torch.cat([scales, self.empty_scale[0].to(scales.dtype)], 0)
        rot = torch.cat([rot, self.empty_rot[0]], 0)
        sem = torch.cat([sem, empty_sem], 0)
        opa = torch.cat([opa, self.empty_opa[0]], 0)
        R = ops.rotation_matrix(rot)
        cov_inv = torch.matmul(R.transpose(-1, -2) * (1.0 / (scales * scales)).unsqueeze(-2), R)
        return dict(means=means, scales=scales, opacities=opa[:, 0], semantics=sem, cov_inv=cov_inv)

    def forward(self, anchor, mask):
        """mask (200,200,16) bool -> logits (M,18) for the M masked voxels, in mask order."""
        dev = anchor.device
        flat = mask.flatten()
        xyz = self.gt_xyz.reshape(-1, 3)[flat]
        index = torch.full((flat.numel(),), -1, dtype=torch.long, device=dev)
        index[flat] = torch.arange(xyz.shape[0], device=dev)
        g = self.gaussians(anchor)
        return ops.splat(xyz, index, voxel=VOXEL, scale_multiplier=SCALE_MULTIPLIER, **g)


class FrontOccModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = ResNet50()
        self.neck = FPN()
        self.lifter = Lifter()
        self.encoder = Encoder()
        self.head = Head()

    def features(self, img):
        """img (1,3,448,800) -> list of 4 FPN maps (1,128,h,w) at stride 8, 16, 32, 64."""
        return self.neck(self.backbone(img))

    def forward(self, img, proj, mask, winners=None, trace=None, all_layers=False):
        """img (1,3,448,800), proj (4,4) lidar->input pixels, mask (200,200,16) bool.
        Returns (logits [last layer, or both returned layers if all_layers] each (M,18), anchors list)."""
        f = self.features(img)
        if trace is not None:
            for i, x in enumerate(f):
                trace[f"fpn{i}"] = x
        image_wh = proj.new_tensor([float(img.shape[-1]), float(img.shape[-2])])
        preds = self.encoder(self.lifter.anchor, [x[0] for x in f], proj, image_wh, winners, trace)
        use = preds if all_layers else preds[-1:]
        return [self.head(a, mask) for a in use], preds


def load(checkpoint):
    sd = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd)
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    m = FrontOccModel()
    m.load_state_dict(sd, strict=True)
    return m.eval()
