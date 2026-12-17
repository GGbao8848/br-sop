"""YOLOX 本地 CPU 训练（Apache-2.0，无 NVIDIA 也能跑）。

这是对 YOLOX 官方 trainer 的最小化 CPU 适配（官方硬编码 CUDA）：
- DataPrefetcher -> CPU 版本
- trainer.device -> cpu，关闭 AMP
- 跳过 COCO 评测（评测需要 JIT 编译 C++ op）
- random_resize 固定尺寸

先决条件（一次性）:
    git clone --depth 1 https://github.com/Megvii-BaseDetection/YOLOX.git third_party/YOLOX
    uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    uv pip install loguru tqdm thop ninja tabulate psutil tensorboard pycocotools onnx pyyaml opencv-python numpy
    uv pip install --no-deps -e third_party/YOLOX

数据准备（YOLOX 要求 data-root/annotations/*.json + data-root/images/train2017/*.jpg）:
    python legacy/training/yolo2coco.py --data datasets/my_sop/data.yaml --split train \
        --out datasets/my_sop/annotations/train.json

训练:
    python legacy/training/train_yolox_cpu.py --model tiny --classes 3 --size 416 --epochs 100 --batch 8 \
        --data-root datasets/my_sop --train-ann train.json --ckpt yolox_tiny.pth --out runs
"""
import argparse
import contextlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "YOLOX"))

import torch  # noqa: E402

torch.cuda.set_device = lambda *a, **k: None
try:
    torch.cuda.amp.autocast = lambda *a, **k: contextlib.nullcontext()
except Exception:  # noqa: BLE001
    pass

import yolox.core.trainer as trainer_mod  # noqa: E402
from yolox.exp import Exp  # noqa: E402

MODEL_CFG = {
    "nano": (0.33, 0.25),
    "tiny": (0.33, 0.375),
    "s": (0.33, 0.50),
    "m": (0.67, 0.75),
    "l": (1.00, 1.00),
    "x": (1.33, 1.25),
}


class CpuPrefetcher:
    def __init__(self, loader):
        self.loader = iter(loader)
        self.next_input = self.next_target = None
        self.preload()

    def preload(self):
        try:
            self.next_input, self.next_target, _, _ = next(self.loader)
        except StopIteration:
            self.next_input = self.next_target = None

    def next(self):
        inp, tgt = self.next_input, self.next_target
        self.preload()
        return inp, tgt


trainer_mod.DataPrefetcher = CpuPrefetcher

_orig_init = trainer_mod.Trainer.__init__


def _init(self, exp, args):
    _orig_init(self, exp, args)
    self.device = "cpu"
    self.scaler = torch.amp.GradScaler("cpu", enabled=False)


trainer_mod.Trainer.__init__ = _init
trainer_mod.Trainer.after_epoch = lambda self: self.save_ckpt(ckpt_name="latest")


def _resume(self, model):
    self.start_epoch = 0
    if self.args.ckpt:
        ckpt = torch.load(self.args.ckpt, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt)
        model.load_state_dict(state, strict=False)
        print(f"已加载预训练权重（跳过不匹配的 head）: {self.args.ckpt}")
    return model


trainer_mod.Trainer.resume_train = _resume


def _train_no_catch(self):
    self.before_train()
    self.train_in_epoch()
    self.after_train()


trainer_mod.Trainer.train = _train_no_catch


class CpuExp(Exp):
    def __init__(self, model, num_classes, size, data_root, train_ann, train_name, epochs, name):
        super().__init__()
        self.num_classes = num_classes
        self.depth, self.width = MODEL_CFG[model]
        self.input_size = self.test_size = (size, size)
        self.random_size = (10, 20)
        self.max_epoch = epochs
        self.warmup_epochs = 0
        self.no_aug_epochs = 0
        self.eval_interval = 100000
        self.data_num_workers = 0
        self.save_history_ckpt = False
        self.data_root = str(Path(data_root).resolve())
        self.train_ann = train_ann
        self.train_name = train_name
        self.exp_name = name

    def random_resize(self, data_loader, epoch, rank, is_distributed):
        h, w = self.input_size
        return h, w

    def get_dataset(self, cache=False, cache_type="ram"):
        from yolox.data import COCODataset, TrainTransform

        return COCODataset(
            data_dir=self.data_root,
            json_file=self.train_ann,
            name=self.train_name,
            img_size=self.input_size,
            preproc=TrainTransform(
                max_labels=50, flip_prob=self.flip_prob, hsv_prob=self.hsv_prob
            ),
            cache=cache,
            cache_type=cache_type,
        )

    def get_evaluator(self, batch_size, is_distributed):
        return None  # CPU 验证阶段跳过 COCO 评测（需要 C++/CUDA 扩展）


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tiny", choices=list(MODEL_CFG))
    ap.add_argument("--classes", type=int, required=True)
    ap.add_argument("--size", type=int, default=416)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--data-root", required=True, help="数据集根目录（含 annotations/ 与 images/）")
    ap.add_argument("--train-ann", default="train2017.json", help="annotations/ 下的 json 文件名")
    ap.add_argument("--train-name", default="images/train2017", help="图片子目录（相对 data-root）")
    ap.add_argument("--ckpt", default=None, help="COCO 预训练权重，如 yolox_tiny.pth")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--name", default="yolox_cpu")
    args = ap.parse_args()

    exp = CpuExp(
        args.model, args.classes, args.size, args.data_root,
        args.train_ann, args.train_name, args.epochs, args.name,
    )
    exp.output_dir = str(Path(args.out).resolve())
    train_args = argparse.Namespace(
        batch_size=args.batch,
        ckpt=args.ckpt,
        exp_file=None,
        experiment_name=args.name,
        fp16=False,
        occupy=False,
        cache=None,
        logger="tensorboard",
        local_rank=0,
        resume=False,
    )

    trainer = trainer_mod.Trainer(exp, train_args)
    t0 = time.perf_counter()
    try:
        trainer.train()
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    total = time.perf_counter() - t0
    iters = len(trainer.train_loader)
    print(f"\n总耗时 {total:.1f}s, {iters} iter/epoch, {total / max(iters, 1):.2f} s/iter")


if __name__ == "__main__":
    main()
