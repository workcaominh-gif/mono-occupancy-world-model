"""The dense parts of the model as small modules for Core ML, built from the loaded reference model.

Token tensors use the Neural-Engine layout (1, C, 1, N): Linear -> 1x1 convolution, LayerNorm over the channel axis
written as in Apple's ml-ane-transformers. The coordinate maths (key points, projection, anchor update, covariance) is NOT
in these graphs: it runs in fp32 in Metal / Swift, because fp16 has ~3 cm steps at 50 m."""
import torch
import torch.nn as nn

from gwphone import model as M
from gwphone.geometry import MEAN, STD


class LayerNormC(nn.Module):
    def __init__(self, ln: nn.LayerNorm):
        super().__init__()
        self.eps = ln.eps
        self.weight = nn.Parameter(ln.weight.detach().reshape(1, -1, 1, 1).clone())
        self.bias = nn.Parameter(ln.bias.detach().reshape(1, -1, 1, 1).clone())

    def forward(self, x):
        z = x - x.mean(dim=1, keepdim=True)
        z = z * torch.rsqrt((z * z).mean(dim=1, keepdim=True) + self.eps)
        return z * self.weight + self.bias


class ScaleC(nn.Module):
    def __init__(self, s):
        super().__init__()
        self.scale = nn.Parameter(s.scale.detach().reshape(1, -1, 1, 1).clone())

    def forward(self, x):
        return x * self.scale


def conv_form(m):
    """Copy of a Linear / ReLU / LayerNorm / Sequential stack that works on (1,C,1,N)."""
    if isinstance(m, nn.Linear):
        c = nn.Conv2d(m.in_features, m.out_features, 1, bias=m.bias is not None)
        with torch.no_grad():
            c.weight.copy_(m.weight[:, :, None, None])
            if m.bias is not None:
                c.bias.copy_(m.bias)
        return c
    if isinstance(m, nn.LayerNorm):
        return LayerNormC(m)
    if isinstance(m, nn.ReLU):
        return nn.ReLU()
    if isinstance(m, M.Scale):
        return ScaleC(m)
    if isinstance(m, nn.Sequential):
        return nn.Sequential(*[conv_form(x) for x in m])
    raise TypeError(type(m))


class Backbone(nn.Module):
    """Image (1,3,448,800), BGR, raw 0..255 -> four FPN maps. Normalisation is inside the graph."""
    def __init__(self, net):
        super().__init__()
        self.backbone, self.neck = net.backbone, net.neck
        self.register_buffer("mean", torch.tensor(MEAN.tolist()).reshape(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD.tolist()).reshape(1, 3, 1, 1))

    def forward(self, image):
        return tuple(self.neck(self.backbone((image - self.mean) / self.std)))


class AnchorEmbed(nn.Module):
    def __init__(self, ae):
        super().__init__()
        for n in ("xyz_fc", "scale_fc", "rot_fc", "opacity_fc", "semantics_fc", "output_fc"):
            setattr(self, n, conv_form(getattr(ae, n)))

    def forward(self, a):
        x = (self.xyz_fc(a[:, 0:3]) + self.scale_fc(a[:, 3:6]) + self.rot_fc(a[:, 6:10])
             + self.opacity_fc(a[:, 10:11]) + self.semantics_fc(a[:, 11:29]))
        return self.output_fc(x)


class StepA(nn.Module):
    """anchor encoder + the learned half of deformable attention.
    first=True: (anchor, cam) -> (embed, offsets, logits), where x = embed.
    else: (x_prev, anchor, cam) -> (x, embed, offsets (1,18,1,N), logits (1,208,1,N))."""
    def __init__(self, net, k, first):
        super().__init__()
        d = net.encoder.layers[5 * k]
        self.first = first
        self.embed = AnchorEmbed(net.encoder.anchor_encoder)
        self.camera_encoder = conv_form(d.camera_encoder)
        self.learnable_fc = conv_form(d.kps_generator.learnable_fc)
        self.weights_fc = conv_form(d.weights_fc)

    def forward(self, *args):
        if self.first:
            anchor, cam = args
        else:
            x_prev, anchor, cam = args
        embed = self.embed(anchor)
        x = embed if self.first else x_prev + embed
        q = x + embed + self.camera_encoder(cam.reshape(1, 12, 1, 1))
        head = (embed,) if self.first else (x, embed)
        return head + (self.learnable_fc(x), self.weights_fc(q))


class StepB(nn.Module):
    """output projection of the attention, residual concat, FFN, norm."""
    def __init__(self, net, k):
        super().__init__()
        d, f, n = (net.encoder.layers[5 * k + i] for i in (0, 1, 2))
        self.output_proj = conv_form(d.output_proj)
        self.pre_norm = conv_form(f.pre_norm)
        self.ffn = conv_form(f.layers)
        self.identity_fc = conv_form(f.identity_fc)
        self.norm = conv_form(n)

    def forward(self, sampled, x):
        z = self.pre_norm(torch.cat([self.output_proj(sampled), x], dim=1))
        return self.norm(self.identity_fc(z) + self.ffn(z))


class StepC(nn.Module):
    """refinement MLP: raw anchor update (1,29,1,N), including the learned per-channel scale."""
    def __init__(self, net, k):
        super().__init__()
        self.layers = conv_form(net.encoder.layers[5 * k + 4].output_layers)

    def forward(self, x, embed):
        return self.layers(torch.cat([x, embed], dim=1))
