# 6-camera training of the single-camera model (see sixcam_lib.py). Same network as config_front_cached.py (checkpoints interchangeable) except
# lifter/segmentor types that move the anchors to the sample's camera wedge. Images are decoded on the fly (no cache): dataset scale 0.5 = the cached path.
_base_ = ['/content/wm0/front/config_front_r50.py']
resize_lim = [1.0, 1.0]
_fd = [448, 800]
model = dict(type='SixCamSegmentor', lifter=dict(type='SixCamLifter'))
train_dataset_config = dict(type='SixCamDataset', imageset='/content/work6/data/sixcam_infos_train.pkl', cams=[0, 1, 2, 3, 4, 5], scale=0.5)
val_dataset_config = dict(type='SixCamDataset', imageset='/content/work6/data/sixcam_infos_val.pkl', cams=[0], scale=0.5)
train_wrapper_config = dict(type='FrontWrapper', final_dim=_fd, resize_lim=[1.0, 1.0], flip=True)
val_wrapper_config = dict(type='FrontWrapper', final_dim=_fd, resize_lim=[1.0, 1.0], flip=False)
