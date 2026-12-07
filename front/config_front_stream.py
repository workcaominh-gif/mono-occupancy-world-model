# Stage B: streaming world-model fine-tune, front-only. Adapts official config/nusc_surroundocc_stream.py:
#   temporal Gaussians = ego-motion warp (future_decoder) + refine (encoder, num_refine_temporal=3) ; history dropout / frame schedule in run_stream.py
_base_ = ['/content/wm0/front/config_front_cached.py']
pc_range = [-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]
model = dict(lifter=dict(anchor_grad=False),   # official stream cfg: anchors frozen in stage B
             future_decoder=dict(type='FrontDecoderStream', mask_path='/content/front_out/front_mask.npy', pc_range=pc_range, num_anchor=3800, embed_dims=128,
             anchor_prior_kwargs=dict(anchor_resolution=[200, 200, 16], include_opa=True, temporal_feat_dim=0, semantic_dim=18)))
_s = float(__import__('os').environ.get('FRONT_SCALE', '0.5'))
_fd = [int(round(900 * _s)) // 32 * 32, int(round(1600 * _s)) // 32 * 32]    # 0.5 -> [448, 800]; FRONT_SCALE=0.72 -> [640, 1152] (run_stream.py needs --scale 0.72 --cache <dir>)
data_path = 'data/nuscenes/'
train_dataset_config = dict(_delete_=True, type='NuScenes_Scene_SurroundOcc_Dataset_Stream', data_path=data_path, num_frames=10, imageset='data/front_infos_train.pkl', phase='train')
val_dataset_config = dict(_delete_=True, type='NuScenes_Scene_SurroundOcc_Dataset_Stream', data_path=data_path, num_frames=None, imageset='data/front_infos_val.pkl', phase='val')
train_wrapper_config = dict(_delete_=True, type='FrontStreamWrapper', final_dim=_fd, resize_lim=[1.0, 1.0], flip=True, phase='train')
val_wrapper_config = dict(_delete_=True, type='FrontStreamWrapper', final_dim=_fd, resize_lim=[1.0, 1.0], flip=False, phase='val')
