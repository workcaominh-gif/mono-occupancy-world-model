"""Stage A dynamic-object fine-tune helpers (used by run_front_dyn.py / eval_stageA_dyn.py; cwd = GaussianWorld repo, imported after front_lib).
Label ids (SurroundOcc/Occ3D 18-class grid): 0 = ignore, 1 barrier, 2 bicycle, 3 bus, 4 car, 5 construction_vehicle, 6 motorcycle, 7 pedestrian,
8 traffic_cone, 9 trailer, 10 truck, 11..16 static, 17 empty."""
import os, json, numpy as np, torch, torch.nn.functional as F
from loss import GPD_LOSS
from loss.base_loss import BaseLoss
DYN = [2, 3, 4, 5, 6, 7, 9, 10]
CLS = ["barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle", "pedestrian", "traffic_cone", "trailer", "truck",
       "driveable_surface", "other_flat", "sidewalk", "terrain", "manmade", "vegetation"]   # ids 1..16

@GPD_LOSS.register_module()
class FrontFocalCE(BaseLoss):
    """Class-weighted focal cross entropy over labelled (!= ignore_label) voxels, one term per returned encoder layer, averaged. FRONT_FOCAL=gamma adds it."""
    def __init__(self, weight=1.0, gamma=2.0, ignore_label=0, cls_weight=None, input_dict=None, **kw):
        super().__init__(weight)
        self.input_dict = input_dict or {'ce_input': 'ce_input', 'ce_label': 'ce_label'}
        self.gamma = gamma; self.ignore_label = ignore_label
        self.cw = torch.tensor(cls_weight, dtype=torch.float32) if cls_weight is not None else None
        self.loss_func = self.focal
    def focal(self, ce_input, ce_label):
        ls = []
        cw = self.cw.to(ce_input.device) if self.cw is not None else None
        for f in range(ce_input.shape[0]):
            lab = ce_label[f].long().flatten(); v = lab != self.ignore_label
            x = ce_input[f].float().flatten(1)[:, v].t(); y = lab[v]                      # P, C
            lp = F.log_softmax(x, 1).gather(1, y[:, None])[:, 0]
            l = -((1 - lp.exp()).clamp(min=0) ** self.gamma) * lp
            if cw is not None: l = l * cw[y]
            ls.append(l.mean())
        return torch.stack(ls).mean()

def boost_cfg_weights(cfg, mult, log=print):
    """multiply the CELoss cls_weight of the dynamic classes by mult in the loss config (before GPD_LOSS.build); returns the new weight list"""
    for l in cfg.loss.loss_cfgs:
        if l["type"] == "CELoss" and l.get("cls_weight") is not None:
            w = list(l["cls_weight"])
            for c in DYN: w[c] = w[c] * mult
            l["cls_weight"] = w; log("CE cls_weight dyn x%g ->" % mult, [round(float(x), 3) for x in w]); return w
    raise RuntimeError("no CELoss with cls_weight found")

def add_focal(cfg, gamma, weight, ce_weights):
    cfg.loss.loss_cfgs.append(dict(type="FrontFocalCE", weight=weight, gamma=gamma, ignore_label=0, cls_weight=ce_weights))

class WeightedShardSampler(torch.utils.data.Sampler):
    """Oversampling: each epoch draws N = len(weights) global indices with replacement ~ weights (same draw on every rank, seeded by epoch), rank takes a strided shard.
    Same length semantics as DistributedSampler(drop_last=True)."""
    def __init__(self, weights, world, rank, seed=0):
        self.p = torch.as_tensor(weights, dtype=torch.double); self.p = self.p / self.p.sum()
        self.world, self.rank, self.seed, self.epoch = world, rank, seed, 0; self.n = (len(self.p) // world) * world
    def set_epoch(self, e): self.epoch = e
    def __iter__(self):
        g = torch.Generator(); g.manual_seed(self.seed * 100003 + self.epoch)
        idx = torch.multinomial(self.p, self.n, replacement=True, generator=g)
        return iter(idx[self.rank::self.world].tolist())
    def __len__(self): return self.n // self.world

@torch.no_grad()
def evaluate_dyn(model, loader, tag, log=print, ncls=18):
    """Same forward/mask logic as run_front.evaluate (last returned layer), but accumulates one 18x18 confusion matrix (rows GT, cols pred; GT 0 = ignore skipped)
    so per-class IoU, recall and pred/GT count come from the SAME frames as the headline mIoU/IoU. Voxels scored = front wedge, label != 0."""
    import time
    model.eval(); cm = torch.zeros(ncls, ncls, dtype=torch.long, device="cuda"); t0 = time.time(); n = 0
    for imgs, metas, label in loader:
        imgs, label = imgs.cuda(), label.cuda()
        out = model(imgs=imgs, metas=metas, label=label, test_mode=True)
        pr = out["ce_input"].argmax(1).long()[-1]; lb = out["ce_label"].long()[-1]
        mm_ = metas[0]["front_mask"]; mm_ = mm_[out["front_box"]] if out.get("front_box") is not None else mm_
        m = torch.as_tensor(mm_).cuda().flatten(); pr = pr.flatten()[m]; lb = lb.flatten()[m]
        k = lb != 0; cm += torch.bincount(lb[k] * ncls + pr[k], minlength=ncls * ncls).view(ncls, ncls); n += 1
    cm = cm.double().cpu().numpy(); tp = np.diag(cm); gt = cm.sum(1); pd = cm.sum(0)
    iou = tp / np.maximum(gt + pd - tp, 1); rec = tp / np.maximum(gt, 1)
    occ = np.arange(ncls); sem = [c for c in range(1, 17)]
    # geometric IoU (occupied = class 1..16 vs empty 17), same definition as run_front
    po = (np.arange(ncls) > 0) & (np.arange(ncls) < 17); tpo = cm[np.ix_(po, po)].sum(); gto = cm[po].sum(); pdo = cm[:, po].sum(); giou = tpo / max(gto + pdo - tpo, 1)
    dyn_gt = gt[DYN].sum(); dyn_pd = pd[DYN].sum(); dyn_tp = tp[DYN].sum()
    # dynamic-as-any-occupied recall: GT dynamic voxel predicted as ANY occupied class (geometry kept even if class wrong)
    dyn_occ = cm[np.ix_(DYN, np.where(po)[0])].sum()
    res = dict(tag=tag, frames=n, mIoU=float(iou[sem].mean()), IoU=float(giou), dyn_mIoU=float(iou[DYN].mean()),
               per_class_iou={CLS[c - 1]: float(iou[c]) for c in sem}, per_class_recall={CLS[c - 1]: float(rec[c]) for c in sem},
               dyn_iou={CLS[c - 1]: float(iou[c]) for c in DYN}, dyn_recall={CLS[c - 1]: float(rec[c]) for c in DYN},
               dyn_gt_vox=int(dyn_gt), dyn_pred_vox=int(dyn_pd), dyn_pred_over_gt=float(dyn_pd / max(dyn_gt, 1)), dyn_recall_cls=float(dyn_tp / max(dyn_gt, 1)),
               dyn_recall_occ=float(dyn_occ / max(dyn_gt, 1)), seconds=time.time() - t0)
    log("EVALDYN", json.dumps(res)); return res

def passes(base, new, max_drop=0.3):
    """gate: dynamic mIoU up AND overall mIoU (points) not down by more than max_drop"""
    return bool(new["dyn_mIoU"] > base["dyn_mIoU"] and 100 * (base["mIoU"] - new["mIoU"]) <= max_drop)
