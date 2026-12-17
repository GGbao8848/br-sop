"""Class-name parsing shared by the inference utilities and dataset converter."""
from pathlib import Path

COCO80 = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]

def parse_names(spec):
    if spec == "coco80":
        return COCO80
    p = Path(spec)
    if p.exists():
        import yaml
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        names = data["names"]
        if isinstance(names, dict):
            return [names[k] for k in sorted(names, key=int)]
        return list(names)
    return [x.strip() for x in spec.split(",") if x.strip()]
