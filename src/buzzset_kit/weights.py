"""Released BuzzSet checkpoints: local lookup and download from Sciebo on first use.

    from buzzset_kit.weights import get_model_weights
    path = get_model_weights("rfdetr/rfdetr_large_640_seed42.pth")
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path

# Public Sciebo share with the checkpoints: https://uni-bonn.sciebo.de/s/<token>
SCIEBO_TOKEN = "KRExkxfJ34STGjE"
_URL = "https://uni-bonn.sciebo.de/public.php/dav/files/{token}/{file}"

WEIGHTS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "model_weights"

# Released checkpoints (path under WEIGHTS_DIR) -> sha256. Same paths in the Sciebo share.
CHECKPOINTS = {
    "rfdetr/rfdetr_large_640_seed0.pth": "91774ffc4a2289b4a6d14472f5f360fbe55b05e877aa6ac4787b33cb62ca4799",
    "rfdetr/rfdetr_large_640_seed42.pth": "ba24bd78ee1ef8653f6dd06bec92e63182ed524811343faedc51de56acdc5f93",
    "rfdetr/rfdetr_large_640_seed66.pth": "a85c647a3392c146aed96593b8b6dc348f25fb645ab098e78627069eef0d7134",
    "yolo/yolo26x_640_seed0.pt": "2abebc7248e9496f9353cc2dd2b716e7d2ec322a52dd2642c37310f569a95edd",
    "yolo/yolo26x_640_seed42.pt": "120acd5e407fc122ac78c5c11a8264872b41ac7a65c770770f1f6bb365270b46",
    "yolo/yolo26x_640_seed66.pt": "8936b358fa3787d61ffb4e7b1c7af1ca4ac09f31e146f7b505ed2125c8902ecf",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_model_weights(name: str = "rfdetr/rfdetr_large_640_seed42.pth") -> Path:
    """Path of a checkpoint under data/model_weights/, downloading a released one on first use."""
    path = Path(name) if Path(name).is_absolute() else WEIGHTS_DIR / name
    if path.exists():
        return path
    if name not in CHECKPOINTS:
        raise FileNotFoundError(f"{path} does not exist and is not a released checkpoint: {sorted(CHECKPOINTS)}")

    url = _URL.format(token=SCIEBO_TOKEN, file=name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {url} -> {path}")
    try:
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        digest = _sha256(tmp)
        if digest != CHECKPOINTS[name]:
            raise RuntimeError(f"Checksum mismatch for {name}: got {digest}, expected {CHECKPOINTS[name]}")
        tmp.rename(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path
