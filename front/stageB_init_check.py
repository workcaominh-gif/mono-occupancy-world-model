import os, sys, torch, numpy as np, json
sys.path.insert(0,'/content/wmB4/front'); sys.path.insert(0,os.getcwd())
torch.cuda.set_per_process_memory_fraction(0.15)
import front_lib, stageB_eval as S
from stream_eval_lib import cmat, stats, _pred
NS=int(os.environ.get('NS','3'))
CK='work/runs/front_r50_stageA/stageA/best.pth'
cfgA,mA,iA=S.load_model('/content/wmB4/front/config_front_cached.py',CK)
cfgB,mB,iB=S.load_model('/content/wmB4/front/config_front_r50_stream.py',CK)
print(iA,iB)
front_lib.install_cache('/content/cache',0.5)
LA=S.make_loader(cfgA,NS,'/dev/shm/b0fix/wA',2); LS=S.make_loader(cfgB,NS,'/dev/shm/b0fix/wS',2)
dev=torch.device('cuda')
def sc(cm): s=stats(cm); return round(100*s['miou'],2), round(100*s['iou_geo'],2)
Z=lambda: torch.zeros(18,18,dtype=torch.long,device=dev)
res={k:[Z(),Z()] for k in ['a_A_on_LA','a2_A_on_LS','b_B_single','c_B_stream']}  # [frame0, all]
dump=[]
with torch.no_grad():
    # stage A path
    for imgs,metas,label in LA:
        imgs,label=imgs.cuda(),label.cuda()
        out=mA(imgs=imgs,metas=metas,label=label,test_mode=True)
        pr=out['ce_input'].argmax(1).long()[-1]; lb=out['ce_label'].long()[-1]
        mm=metas[0]['front_mask']; mm=mm[out['front_box']] if out.get('front_box') is not None else mm; m=torch.as_tensor(mm).cuda().flatten()
        c=cmat(pr.flatten()[m],lb.flatten()[m]); res['a_A_on_LA'][1]+=c
    print('LA frames',len(LA))
    firsts=[]
    for imgs,metas,label in LS:
        imgs,label=imgs.cuda(),label.cuda(); n=imgs.shape[1]
        mask=[torch.as_tensor(metas[0][i][0]['front_mask'],device=dev) for i in range(n)]
        labs=[label[0,i].long() for i in range(n)]
        h=None
        for i in range(n):
            m=metas[0][i]
            np.random.seed(1000+i); torch.manual_seed(1000+i)
            oa=mA(imgs=imgs[:,i],metas=m,label=label[:,i:i+1],test_mode=True)
            pa=_pred(oa,mask[i]); c=cmat(pa,labs[i]); res['a2_A_on_LS'][1]+=c; 
            if i==0: res['a2_A_on_LS'][0]+=c
            np.random.seed(1000+i); torch.manual_seed(1000+i)
            ob=mB(imgs=imgs[:,i],metas=metas[0][i],label=label[:,i:i+1],history_anchor=None)
            pb=_pred(ob,mask[i]); c=cmat(pb,labs[i]); res['b_B_single'][1]+=c
            if i==0:
                res['b_B_single'][0]+=c
                dump.append((float((oa['ce_input'].float()-ob['ce_input'].float()).abs().max()), float((oa['history_anchor'][0]-ob['history_anchor'][0]).abs().max()), int((pa!=pb).sum())))
            np.random.seed(1000+i); torch.manual_seed(1000+i)
            oc=mB(imgs=imgs[:,i],metas=metas[0][i],label=label[:,i:i+1],history_anchor=h); h=oc['history_anchor']
            pc=_pred(oc,mask[i]); c=cmat(pc,labs[i]); res['c_B_stream'][1]+=c
            if i==0: res['c_B_stream'][0]+=c
        print('scene done',n,flush=True)
print('frame0 A-vs-B max|dlogit|, max|danchor|, ndiffvox',dump)
for k,(f0,al) in res.items(): print(k,'frame0',sc(f0) if f0.sum() else None,'all',sc(al))
