Front-only R50 world model: state (26/11). Run on a fresh runtime (A100/L4), Drive mounted:
1. mkdir -p /content/wm0/front; upload worldmodel_v0/{colab_setup.sh,prep_data.py} and front/* to /content/wm0[/front]
2. bash colab_setup.sh env; bash colab_setup.sh clone; bash colab_setup.sh ops   (stages are separate calls)
3. Data: extract CAM_FRONT: `python3 front/prep_front.py extract_front /content/data/nuscenes work/raw work/ckpt/nuscenes_temporal_infos_{train,val}.pkl`; labels: `prep_front.py labels work/labels /content/data/surroundocc <both pkls>`; front pkls: `prep_front.py fixpkl` (use the VENV python: system numpy 2 pickles break the venv) -> repo data/front_infos_{train,val}.pkl (copies on Drive runs/front_r50/)
4. mask: make_mask.py (frac 0.1495, 3800 anchors) ; train: run_front.py train config_front_r50.py WORK --max-steps N
5. KNOWN BUG (ref mode): FrontWrapper cam_index for the 6-cam wrapper: official wrapper img_shape is a list per image only for Stream wrapper; ref crashed at metas['img_shape']=imgs_dict['img_shape'] (official non-stream wrapper + F*N path). Use NuScenes_Scene_Occ_DatasetWrapper_Stream or set img_shape handling.
