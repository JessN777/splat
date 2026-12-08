#!/bin/bash
# GARField on v4's dataset (every 3rd frame via train_filenames). Resumable via marker files; logs to STATUS.
cd ~/lab_garfield; export PATH=$PWD/env/bin:$PATH
S(){ echo "$(date '+%F %T') $*" >> STATUS; }
GPU=${GPU:-0}
SAM="--pipeline.datamanager.img-group-model.model-type sam_fb --pipeline.datamanager.img-group-model.sam-model-type vit_h --pipeline.datamanager.img-group-model.sam-model-ckpt models/sam_vit_h_4b8939.pth"
if [ ! -f .garfield_done ]; then
  S "garfield start (GPU $GPU)"; T0=$(date +%s)
  CUDA_VISIBLE_DEVICES=$GPU ns-train garfield --output-dir outputs --vis tensorboard $SAM ${GF_EXTRA} \
     nerfstudio-data --data lab_ns --downscale-factor 2 > logs/garfield.log 2>&1 || { S "garfield FAILED (see logs/garfield.log)"; exit 1; }
  echo $(( $(date +%s) - T0 )) > .garfield_done; S "garfield done in $(cat .garfield_done)s"
fi
GCFG=$(ls -td outputs/*/garfield/*/ | head -1)config.yml
if [ ! -f .gauss_done ]; then
  S "garfield-gauss start (GPU $GPU, garfield ckpt $GCFG)"; T0=$(date +%s)
  CUDA_VISIBLE_DEVICES=$GPU ns-train garfield-gauss --output-dir outputs --vis tensorboard --pipeline.garfield-ckpt $GCFG \
     --pipeline.datamanager.cache-images-type uint8 nerfstudio-data --data lab_ns --downscale-factor 1 > logs/gauss.log 2>&1 \
     || { S "garfield-gauss FAILED (see logs/gauss.log)"; exit 1; }
  echo $(( $(date +%s) - T0 )) > .gauss_done; S "garfield-gauss done in $(cat .gauss_done)s"
fi
for d in outputs/unnamed/garfield outputs/unnamed/garfield-gauss; do
  R=$(ls -td $d/*/ | head -1)
  python - "$R/dataparser_transforms.json" <<'PY' >> STATUS
import json,sys,os,numpy as np
a=json.load(open(sys.argv[1])); b=json.load(open(os.path.expanduser('~/lab_splat_v4/deliver/dataparser_transforms.json')))
dt=np.abs(np.array(a['transform'])-np.array(b['transform'])).max(); ds=abs(a['scale']-b['scale'])
print(f"frame check {sys.argv[1]}: max|dT|={dt:.2e} |ds|={ds:.2e} -> {'MATCH' if dt<1e-6 and ds<1e-7 else 'DIFFERENT'}")
PY
done
S "training finished"
