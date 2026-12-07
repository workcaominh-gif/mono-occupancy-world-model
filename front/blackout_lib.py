"""Fair 'camera covered' step for the Stage B memory test (mode="memory", the default).

Why: the old step (mode="zero_feat") pushed an all-zero feature map through the image layers' output projection, so every encoder layer still received a
(constant) 'image evidence' vector it was never trained on, and the model over-wrote its Gaussians. A memory test must use only what the model carries forward.

Architecture (official GaussianWorld streaming encoder; operation_order = [deformable, ffn, norm, spconv, refine] x num_encoder(4); num_refine_temporal=3):
  image-INDEPENDENT : future_decoder.warp_anchor (ego warp + fill of newly visible area)   model/decoder/gaussian_decoder/gaussian_decoder_stream.py:48-93
                      (ours: front_lib.FrontDecoderStream.warp_anchor, incl. FRONT_WEDGE_FILL)
                      spconv / norm / ffn (per-Gaussian instance features)                   model/encoder/gaussian_encoder/gaussian_encoder.py:96-101
                      refine = SparseGaussian3DRefinementModule (xyz/rot move; semantics refined x temporal_scale from layer num_encoder-num_refine_temporal)
                                                                                             refine_layer.py:47-98, gaussian_encoder.py:114-130
                      head decode (occupancy from the Gaussians)
  image-DEPENDENT   : backbone+neck (not run) and DeformableFeatureAggregation, the ONLY op that reads feature_maps   gaussian_encoder.py:106-113, deformable_layer.py:161+
modes:
  memory        : DeformableFeatureAggregation removed (its image branch contributes exactly 0: residual 'cat' -> [0, instance_feature], 'add' -> instance_feature).
                  spconv, ffn, norm, refine, warp, fill all run as in a normal frame. No new parameters.
  memory_noffn  : like memory, and the ffn that consumes the image branch is skipped too (instance feature passes straight through). Diagnostic.
  memory_refine : only warp + the refine layers run (deformable, ffn, norm, spconv all skipped, instance feature frozen as carried). Strictest, diagnostic.
  zero_feat     : the old test (zeros through the image output_proj, plus the learned cam_missing vector if the model has one). Reference only.
"""
import os, torch

MODES = ("memory", "memory_noffn", "memory_refine", "zero_feat")


def _muted(a, fill, sem_start=11, sem_dim=17):
    if fill and fill > 0:
        a = a.clone(); a[:, -fill:, sem_start:sem_start + sem_dim] = -20.0       # same as demo_v00.mute_fill: fresh fill slots carry no evidence
    return a


def blackout_mode(mode=None):
    m = mode or os.environ.get("BLACKOUT_MODE", "memory")
    assert m in MODES, m
    return m


def step(model, metas, label, history, mode=None):
    mode = blackout_mode(mode)
    prev_anchor, inst = history[:2]
    pred_anchor, inst = model.future_decoder(prev_anchor, metas, inst)      # ego-motion alignment (+ prior fill of new area)
    fill = metas[0]["fill_num"]
    pred_anchor = _muted(pred_anchor, fill)
    patched = []
    for layer in model.encoder.layers:
        cn = layer.__class__.__name__
        if mode == "memory_refine" and cn != "SparseGaussian3DRefinementModule":
            if cn == "DeformableFeatureAggregation":
                layer.forward = lambda instance_feature, *a, **k: instance_feature
            else:                                                             # AsymmetricFFN / LayerNorm / SparseConv*: pass the instance feature through
                layer.forward = lambda x, *a, **k: x
            patched.append(layer)
        elif cn == "DeformableFeatureAggregation":
            def fwd(instance_feature, anchor, anchor_embed, feature_maps, metas_, _l=layer, _i=len(patched)):
                if mode == "zero_feat":
                    feats = torch.zeros(instance_feature.shape[0], instance_feature.shape[1], _l.embed_dims, device=instance_feature.device, dtype=instance_feature.dtype)
                    cm = getattr(model, "cam_missing", None)
                    if cm is not None: feats = feats + cm[_i].to(feats.dtype)
                    out = _l.proj_drop(_l.output_proj(feats))
                else:                                                         # memory*: the image branch is removed, not fed a fake image
                    out = torch.zeros_like(instance_feature)
                return torch.cat([out, instance_feature], dim=-1) if _l.residual_mode == "cat" else out + instance_feature
            layer.forward = fwd; patched.append(layer)
        elif mode == "memory_noffn" and cn == "AsymmetricFFN":
            def ffn_fwd(x, identity=None, _d=layer.embed_dims):
                return x[..., -_d:]                                           # [0, instance_feature] -> instance_feature
            layer.forward = ffn_fwd; patched.append(layer)
    try:
        anchor, inst = model.encoder(pred_anchor, inst, None, metas)          # feature_maps=None: nothing in the memory modes can read it
    finally:
        for l in patched:
            del l.forward
    anchor = [_muted(a, fill) for a in anchor]
    out = {"history_anchor": [anchor[-1].unsqueeze(0).detach(), inst.unsqueeze(0).detach()]}
    anchors = torch.stack(anchor, dim=1)
    label = label.repeat(1, anchors.shape[1], 1, 1, 1)
    return model.head(anchors=anchors, label=label, output_dict=out)
