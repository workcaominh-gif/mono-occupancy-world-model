# Same model/method as config_front_r50.py; images come pre-resized from the uint8 cache (build_cache.py, scale 0.5 -> 450x800, crop 448x800).
# Cached images are already resized => resize_lim [1,1]; install_cache() premultiplies lidar2img by diag(.5,.5,1,1). Geometry identical.
# FRONT_SCALE=0.72 (opt-in, default 0.5): cache built at scale 0.72 (648x1152), crop 640x1152 (bottom-aligned crop_h = 648-640 = 8, crop_w = 0, exactly how
# ImageAug3D crops 450x800 -> 448x800). Train with run_front.py --scale 0.72 --cache <dir with front_s0.72.u8>; install_cache multiplies lidar2img by diag(.72,.72,1,1).
_s = float(__import__('os').environ.get("FRONT_SCALE", "0.5"))
_fd = [int(round(900 * _s)) // 32 * 32, int(round(1600 * _s)) // 32 * 32]    # 0.5 -> [448, 800]; 0.72 -> [640, 1152]
_base_ = ['/content/wm0/front/config_front_r50.py']
resize_lim = [1.0, 1.0]
train_wrapper_config = dict(type='FrontWrapper', final_dim=_fd, resize_lim=[1.0, 1.0], flip=True)
val_wrapper_config = dict(type='FrontWrapper', final_dim=_fd, resize_lim=[1.0, 1.0], flip=False)
