"""Copy a small part of the Kaggle dataset into sample_data/.
Usage: python make_sample.py "C:/path/to/unzipped/dataset"
"""
import random, shutil, sys
from pathlib import Path

src = Path(sys.argv[1])
for split, n in (("train", 200), ("val", 60)):
    imgs = sorted((src / "images" / split).glob("*.jpg"))
    imgs = [p for p in imgs if (src / "labels" / split / f"{p.stem}.txt").exists()]
    random.seed(42)
    picked = random.sample(imgs, min(n, len(imgs)))
    for p in picked:
        for kind, f in (("images", p), ("labels", src / "labels" / split / f"{p.stem}.txt")):
            out = Path("sample_data") / kind / split
            out.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, out / f.name)
    print(split, len(picked), "images copied")
