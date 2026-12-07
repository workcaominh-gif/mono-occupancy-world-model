# Our front-only model, single-frame stage. Derived from official config/nusc_surroundocc_base.py (repo is cloned at runtime).
_base_ = ['/content/gw_work/GaussianWorld/config/nusc_surroundocc_base.py']
amp = False   # we do bf16 inside FrontSegmentor (backbone+neck only); everything after the FPN is fp32
max_epochs = 1
num_cams = 1
num_anchor = 3800   # = round(25600*0.1495 frustum fraction, -2): same Gaussian density as the 6-cam model; see /content/front_out/front_mask_info.json (made by make_mask.py)
image_size = [448, 800]
resize_lim = [0.5, 0.5]
model = dict(
    type='FrontSegmentor',
    backbone=dict(_delete_=True, type='ResNet', depth=50, num_stages=4, out_indices=(0, 1, 2, 3), frozen_stages=1,
                  norm_cfg=dict(type='BN2d', requires_grad=False), norm_eval=True, style='pytorch', with_cp=False,
                  init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),   # ImageNet; FPN identical to R101 config (in 256/512/1024/2048 -> 128 x4 levels)
    lifter=dict(type='FrontLifter', mask_path='/content/front_out/front_mask.npy', num_anchor=num_anchor),
    encoder=dict(deformable_model=dict(num_cams=1)),
    head=dict(type='FrontHead'),
)
train_dataset_config = dict(imageset='data/front_infos_train.pkl')
val_dataset_config = dict(imageset='data/front_infos_val.pkl')
train_wrapper_config = dict(type='FrontWrapper', final_dim=image_size, resize_lim=resize_lim, flip=True)
val_wrapper_config = dict(type='FrontWrapper', final_dim=image_size, resize_lim=resize_lim, flip=False)
train_loader_config = dict(batch_size=1, shuffle=True, num_workers=10)
val_loader_config = dict(batch_size=1, shuffle=False, num_workers=6)
