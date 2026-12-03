# DIRP training code

The package includes the MaskablePPO trainer, UV renderer, detector adapters,
and policy evaluator. The trainer supports YOLOv8, YOLOv11, torchvision
detectors, and RT-DETR. The rendering assets retain their original pixels
and have been stripped of identifying metadata.

Linux / CUDA 12.8 (Python 3.11; compatible NVIDIA driver required):

```bash
bash setup_linux.sh
.venv/bin/python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
.venv/bin/python train.py --detector yolo --yolo-version 8 \
  --yolo-weights yolov8n.pt --detector-device cuda:0 \
  --data data --bgdir data/backgrounds --paint yellow --seed 1000 \
  --num-envs 1 --vec dummy --n-steps 1024 --batch-size 1024 \
  --total-steps 800000 --eval-K 3 --grid-cell 16 \
  --lambda-day 0 --area-cap-mode soft --area-cap-frac 0.30
```

Run these commands from the `training/` directory. Initial detector weight
downloads require network access. For a short smoke test, change the rollout and
batch sizes to 8 and the total step count to 16.

The trainer writes policies, VecNormalize statistics, and logs under `runs/`.
Use `python train.py --help` to see the training options and
`python -m tools.eval_policy --help` to evaluate a saved policy with its matching
VecNormalize statistics. The archive includes the saved per-detector evaluation
settings in `../data/supplementary/`.
