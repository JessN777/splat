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
# newest garfield run that saved a checkpoint (skips runs that crashed before saving)
GRUN=$(for d in $(ls -td outputs/*/garfield/*/ 2>/dev/null); do ls "$d"nerfstudio_models/*.ckpt >/dev/null 2>&1 && { echo "$d"; break; }; done)
[ -n "$GRUN" ] || { S "no finished garfield run under outputs/*/garfield/"; exit 1; }
GCFG=${GRUN}config.yml
if [ ! -f .gauss_done ]; then
  S "garfield-gauss start (GPU $GPU, garfield ckpt $GCFG)"; T0=$(date +%s)
  CUDA_VISIBLE_DEVICES=$GPU ns-train garfield-gauss --output-dir outputs --vis tensorboard --pipeline.garfield-ckpt $GCFG \
     --pipeline.datamanager.cache-images-type uint8 nerfstudio-data --data lab_ns --downscale-factor 1 > logs/gauss.log 2>&1 \
     || { S "garfield-gauss FAILED (see logs/gauss.log)"; exit 1; }
  echo $(( $(date +%s) - T0 )) > .gauss_done; S "garfield-gauss done in $(cat .gauss_done)s"
fi
GRUN_GAUSS=$(ls -td outputs/*/garfield-gauss/*/ 2>/dev/null | head -1)
[ -n "$GRUN_GAUSS" ] || { S "no garfield-gauss run under outputs/*/garfield-gauss/"; exit 1; }
for R in "$GRUN" "$GRUN_GAUSS"; do
  python - "${R}dataparser_transforms.json" <<'PY' >> STATUS || { S "frame check FAILED for $R: stop, do not cluster"; exit 1; }
import json,sys,os,numpy as np
a=json.load(open(sys.argv[1])); b=json.load(open(os.path.expanduser('~/lab_splat_v4/deliver/dataparser_transforms.json')))
dt=np.abs(np.array(a['transform'])-np.array(b['transform'])).max(); ds=abs(a['scale']-b['scale'])
ok=dt<1e-6 and ds<1e-7
print(f"frame check {sys.argv[1]}: max|dT|={dt:.2e} |ds|={ds:.2e} -> {'MATCH' if ok else 'DIFFERENT'}")
sys.exit(0 if ok else 1)
PY
done
S "training finished"
