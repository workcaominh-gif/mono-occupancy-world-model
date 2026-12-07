import os, sys, torch, numpy as np, json
sys.path.insert(0,'/content/wmB4/front'); sys.path.insert(0,os.getcwd())
torch.cuda.set_per_process_memory_fraction(0.15)
import front_lib, stageB_eval as S
from stream_eval_lib import cmat, stats, _pred, BINS, BIN_NAMES
CK='work/runs/front_r50_stageA/stageA/best.pth'
cfgB,mB,iB=S.load_model('/content/wmB4/front/config_front_r50_stream.py',CK)
front_lib.install_cache('/content/cache',0.5)
LS=S.make_loader(cfgB,20,'/dev/shm/b0fix/wS20',3)
dev=torch.device('cuda'); bins=[torch.zeros(18,18,dtype=torch.long,device=dev) for _ in BINS]; nsc=0
with torch.no_grad():
    for imgs,metas,label in LS:
        imgs,label=imgs.cuda(),label.cuda(); n=imgs.shape[1]; h=None
        for i in range(n):
            np.random.seed(1000+i); torch.manual_seed(1000+i)
            o=mB(imgs=imgs[:,i],metas=metas[0][i],label=label[:,i:i+1],history_anchor=h); h=o['history_anchor']
            m=torch.as_tensor(metas[0][i][0]['front_mask'],device=dev); pr=_pred(o,m)
            bins[[b for b,(lo,hi) in enumerate(BINS) if lo<=i<hi][0]]+=cmat(pr,label[0,i].long())
        nsc+=1; print('scene',nsc,n,flush=True)
tot=sum(bins); s=stats(tot)
print('RESULT stream20 all miou %.2f iou %.2f'%(100*s['miou'],100*s['iou_geo']))
for nm,b in zip(BIN_NAMES,bins): 
    if b.sum(): s=stats(b); print('bin',nm,'%.2f %.2f'%(100*s['miou'],100*s['iou_geo']))
