"""Download the five LWM 2025 Challenge downstream tasks from Wi-Lab's Hugging Face repo.

    python scripts/download_tasks.py --out downstream

The task data belongs to Wi-Lab (https://huggingface.co/wi-lab/lwm-competition-2025)
and is not redistributed here.
"""
import argparse
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

p = argparse.ArgumentParser()
p.add_argument("--out", default="downstream", help="folder that will contain task_1 ... task_5")
args = p.parse_args()

patterns = [f"task_{t}/{f}" for t in range(1, 6)
            for f in ("config.json", "train_data.pt", "val_data.pt", "test_data.pt")]
src = Path(snapshot_download("wi-lab/lwm-competition-2025", allow_patterns=patterns))

out = Path(args.out)
for t in range(1, 6):
    dst = out / f"task_{t}"
    dst.mkdir(parents=True, exist_ok=True)
    for f in (src / f"task_{t}").iterdir():
        shutil.copy2(f, dst / f.name)
    print(f"task_{t} -> {dst}")
