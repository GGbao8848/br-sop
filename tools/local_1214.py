"""Private inputs for the December offline experiments only."""
import json
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "datasets/private_1214/config.json"


def load_local(key):
    if not CONFIG.is_file():
        raise FileNotFoundError(f"Offline experiment requires {CONFIG} ({key})")
    value = json.loads(CONFIG.read_text(encoding="utf-8-sig"))[key]
    if key == "CLICKS":
        return {name: {int(i): xy for i, xy in pts.items()} for name, pts in value.items()}
    if key == "V09":
        return {int(i): xy for i, xy in value.items()}
    return value
