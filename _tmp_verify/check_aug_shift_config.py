"""一次性核验：扫所有配置里的 data_augment，列出 random_time_shift 的实际生效值。"""

import glob
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

paths = sorted(glob.glob("configs/*.yaml")) + sorted(glob.glob("hpc/*.yaml"))
for path in paths:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    aug = (cfg.get("train") or {}).get("data_augment")
    if isinstance(aug, bool):
        # create_dataloader 对布尔写法归一化：True -> random_time_shift 1
        shift = 1 if aug else 0
        shown = f"{aug!r} (bool -> shift {shift})"
    else:
        shift = int((aug or {}).get("random_time_shift", 0))
        shown = f"shift {shift}"
    window = (cfg.get("data") or {}).get("window_frames")
    print(f"{path:50s} window_frames={window!s:5s} {shown}")
