"""把 YOLOX 训练 checkpoint 导出为 ONNX（CPU 即可，无需 NVIDIA）。

用法:
    python legacy/training/export_yolox_onnx.py -f third_party/YOLOX/exps/default/yolox_tiny.py \
        -c runs/yolox_tiny_cpu_test/latest_ckpt.pth -o yolox_tiny_trained.onnx --size 416
"""
import argparse
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "YOLOX"))

from yolox.exp import get_exp  # noqa: E402
from yolox.models.network_blocks import SiLU  # noqa: E402
from yolox.utils import replace_module  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-f", "--exp-file", required=True)
    ap.add_argument("-c", "--ckpt", required=True)
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--size", type=int, default=None, help="默认取 exp.test_size")
    ap.add_argument("--opset", type=int, default=11)
    ap.add_argument("--dynamic", action="store_true")
    args = ap.parse_args()

    exp = get_exp(args.exp_file, None)
    model = exp.get_model()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if "model" in ckpt:
        ckpt = ckpt["model"]
    model.load_state_dict(ckpt)
    model.eval()
    model = replace_module(model, nn.SiLU, SiLU)

    size = args.size or exp.test_size[0]
    dummy = torch.randn(1, 3, size, size)
    kwargs = {}
    if args.dynamic:
        kwargs["dynamic_axes"] = {"images": {0: "batch"}, "output": {0: "batch"}}

    try:
        torch.onnx.export(
            model, dummy, args.output,
            input_names=["images"], output_names=["output"],
            opset_version=args.opset, do_constant_folding=True,
            dynamo=False, **kwargs,
        )
    except TypeError:
        torch.onnx.export(
            model, dummy, args.output,
            input_names=["images"], output_names=["output"],
            opset_version=args.opset, do_constant_folding=True, **kwargs,
        )
    print(f"已导出: {args.output} (输入 1x3x{size}x{size})")


if __name__ == "__main__":
    main()
