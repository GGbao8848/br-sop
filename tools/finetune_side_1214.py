"""Run from the GPU checkout root with its CUDA-enabled train_yolox_cpu.py."""
import hashlib
import argparse
import csv
from pathlib import Path
import sys
import random
import cv2
import numpy as np
import torch

# Historical GPU checkouts can still provide their CUDA-adapted engine.
sys.path[:0] = [str(Path.cwd()), str(Path(__file__).resolve().parents[1] / "legacy" / "training")]
import train_yolox_cpu as engine

DATA = Path("datasets/sop_tool_side_1214")
BASE = Path("runs/sop_tool_side_tiny640_e300_all241/latest_ckpt.pth")
RUN = Path("runs/side1214_v1")
EPOCHS = 40
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", choices=("side", "top"), default="side")
    args = parser.parse_args()
    top = args.view == "top"
    if top:
        DATA = Path("datasets/sop_tool_top_1214")
        BASE = Path("runs/side1214_v1/tool_side_1214_v1.pth")
        RUN = Path("runs/top1214_v1")
        EPOCHS = 60
    with (DATA / "manifest.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len({r["sha256"] for r in rows}) == len(rows) == (245 if top else 329)
    assert all(r["view"] == args.view and r["decision"] == "keep" for r in rows)
    assert all(len({r["split"] for r in rows if r["video"] == vid}) == 1
               for vid in {r["video"] for r in rows})
    for r in rows:
        assert hashlib.sha256((DATA/r["file"]).read_bytes()).hexdigest() == r["sha256"]
    random.seed(1214)
    np.random.seed(1214)
    torch.manual_seed(1214)
    torch.set_num_threads(2)
    cv2.setNumThreads(0)
    old_init = engine.CpuExp.__init__

    def init(exp, *args, **kwargs):
        old_init(exp, *args, **kwargs)
        exp.basic_lr_per_img = 0.004 / 64
        exp.mosaic_prob = 0.35
        exp.mosaic_scale = (0.65, 1.35)
        exp.degrees = 10.0 if top else 5.0
        exp.enable_mixup = False
        exp.print_interval = 5
        exp.seed = 1214

    def save(trainer):
        epoch = trainer.epoch + 1
        if epoch % 5 == 0 or epoch == 1:
            model = trainer.ema_model.ema
            torch.save(dict(model=model.state_dict(), epoch=epoch), RUN/f"e{epoch:03d}.pth")
            print("snapshot", epoch, flush=True)

    engine.CpuExp.__init__ = init
    engine.trainer_mod.Trainer.after_epoch = save
    sys.argv = ["train_yolox_cpu.py", "--model", "tiny", "--classes", "1", "--size", "640",
                "--batch", "16", "--epochs", str(EPOCHS), "--no-aug-epochs", "11" if top else "9",
                "--workers", "4", "--fp16", "--device", "cuda:0", "--data-root", str(DATA),
                "--train-ann", "train.json", "--train-name", "images/train", "--ckpt", str(BASE),
                "--out", "runs", "--name", RUN.name]
    engine.main()
