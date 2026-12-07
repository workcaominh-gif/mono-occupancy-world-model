"""Scene VAE for 3-D occupancy (OccWorld style: class embedding, height folded into channels, 2-D conv enc/dec, 4x down) with a
continuous Gaussian latent (DOME style). Input (B,200,200,16) uint8 labels -> latent (B,C,50,50); logits (B,18,200,200,16)."""
import torch, torch.nn as nn, torch.nn.functional as F

NCLS = 18; EMPTY = 17; Z = 16
CLS_W = [1.01552756, 1.06897009, 1.30013094, 1.07253735, 0.94637502, 1.10087012, 1.26960524, 1.06258364, 1.189019, 1.06217292,
         1.00595144, 0.85706115, 1.03923299, 0.90867526, 0.8936431, 0.85486129, 0.8527829, 0.5]   # Stage A CE weights, index 0..17 (0 ignored)

def gn(c): return nn.GroupNorm(16, c)
class Res(nn.Module):
    def __init__(s, c):
        super().__init__(); s.n1 = gn(c); s.c1 = nn.Conv2d(c, c, 3, padding=1); s.n2 = gn(c); s.c2 = nn.Conv2d(c, c, 3, padding=1)
    def forward(s, x):
        h = s.c1(F.silu(s.n1(x))); h = s.c2(F.silu(s.n2(h))); return x + h

class OccVAE(nn.Module):
    def __init__(s, emb=8, ch=(128, 192, 256), lat=64):
        super().__init__()
        s.lat = lat; s.emb = nn.Embedding(NCLS, emb); c0 = Z * emb
        s.inp = nn.Conv2d(c0, ch[0], 3, padding=1)
        s.e0 = Res(ch[0]); s.d1 = nn.Conv2d(ch[0], ch[1], 4, 2, 1); s.e1 = Res(ch[1]); s.d2 = nn.Conv2d(ch[1], ch[2], 4, 2, 1)
        s.e2 = nn.Sequential(Res(ch[2]), Res(ch[2])); s.to_lat = nn.Sequential(gn(ch[2]), nn.SiLU(), nn.Conv2d(ch[2], 2 * lat, 1))
        s.from_lat = nn.Conv2d(lat, ch[2], 3, padding=1); s.m2 = nn.Sequential(Res(ch[2]), Res(ch[2]))
        s.u2 = nn.ConvTranspose2d(ch[2], ch[1], 4, 2, 1); s.m1 = Res(ch[1]); s.u1 = nn.ConvTranspose2d(ch[1], ch[0], 4, 2, 1); s.m0 = Res(ch[0])
        s.out = nn.Sequential(gn(ch[0]), nn.SiLU(), nn.Conv2d(ch[0], Z * NCLS, 1))
    def embed(s, occ):                       # (B,X,Y,Z) uint8/long -> (B,Z*emb,X,Y); noise (0) is treated as empty on the input side
        o = occ.long(); o = torch.where(o == 0, torch.full_like(o, EMPTY), o)
        e = s.emb(o); B, X, Y, _, E = e.shape
        return e.permute(0, 3, 4, 1, 2).reshape(B, Z * E, X, Y)
    def encode(s, occ):
        h = s.inp(s.embed(occ)); h = s.e0(h); h = s.e1(s.d1(h)); h = s.e2(s.d2(h))
        mu, lv = s.to_lat(h).chunk(2, 1); return mu, lv.clamp(-12, 4)
    def decode(s, z):
        h = s.m2(s.from_lat(z)); h = s.m1(s.u2(h)); h = s.m0(s.u1(h)); o = s.out(h)   # (B,Z*18,X,Y)
        B, _, X, Y = o.shape
        return o.reshape(B, Z, NCLS, X, Y).permute(0, 2, 3, 4, 1)                     # (B,18,X,Y,Z)
    def forward(s, occ, sample=True):
        mu, lv = s.encode(occ); z = mu + torch.randn_like(mu) * (0.5 * lv).exp() if sample else mu
        return s.decode(z), mu, lv

def kl_loss(mu, lv): return 0.5 * (mu.float() ** 2 + lv.float().exp() - 1 - lv.float()).mean()

def lovasz_grad(gt_sorted):
    p = len(gt_sorted); gts = gt_sorted.sum(); inter = gts - gt_sorted.cumsum(0); union = gts + (1 - gt_sorted).cumsum(0)
    j = 1. - inter / union
    if p > 1: j[1:p] = j[1:p] - j[0:-1]
    return j

def lovasz_softmax(logits, lab, valid):
    """logits (18,N), lab (N,), valid (N,) bool. Mean Lovasz-softmax over classes 1..17 present in the labels."""
    pr = logits[:, valid].float().softmax(0); lb = lab[valid]; ls = []
    for c in range(1, NCLS):
        fg = (lb == c).float()
        if fg.sum() == 0: continue
        err = (fg - pr[c]).abs(); es, perm = torch.sort(err, 0, descending=True)
        ls.append(torch.dot(es, lovasz_grad(fg[perm])))
    return torch.stack(ls).mean() if ls else logits.sum() * 0

def recon_loss(logits, occ, w_ce=1.0, w_lov=1.0):
    lab = occ.long(); B = lab.shape[0]
    ce = F.cross_entropy(logits.float(), lab, weight=logits.new_tensor(CLS_W, dtype=torch.float32), ignore_index=0)
    lv = torch.stack([lovasz_softmax(logits[b].flatten(1), lab[b].flatten(), lab[b].flatten() != 0) for b in range(B)]).mean()
    return w_ce * ce + w_lov * lv, ce.detach(), lv.detach()
