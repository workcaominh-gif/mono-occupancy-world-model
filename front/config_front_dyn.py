# Stage A dynamic fine-tune config = config_front_cached.py (448x800, cached 0.5 images) + CLEAN val transform:
# the stock val wrapper defaulted to phase='train', i.e. PhotoMetricDistortion (random brightness/contrast/hue jitter) was applied at eval. phase='val' removes it.
_base_ = ['/content/wmA2/front/config_front_cached.py']
val_wrapper_config = dict(type='FrontWrapper', final_dim=[448, 800], resize_lim=[1.0, 1.0], flip=False, phase='val')
