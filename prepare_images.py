"""Extract the cropped single-cell images (CROPPED/ folder of each class archive) and cache them as a
fixed-size uint8 array with ids aligned to the feature tables.

Usage: python src/prepare_images.py --raw_dir <dir with im_*.7z> --size 128 --out data/cells_128.npz
"""
import argparse, re, subprocess, tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from data import CLASSES

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--out", default="data/cells_128.npz")
    a = ap.parse_args()
    X, labels, img_ids, cell_ids, sizes = [], [], [], [], []
    for cls in CLASSES:
        arc = Path(a.raw_dir) / f"im_{cls}.7z"
        with tempfile.TemporaryDirectory() as tmp:
            # bsdtar (libarchive) reads 7z; extract only the cropped single-cell bitmaps
            subprocess.run(["bsdtar", "-xf", str(arc), "-C", tmp, f"im_{cls}/CROPPED/*.bmp"], check=True)
            files = sorted(Path(tmp, f"im_{cls}", "CROPPED").glob("*.bmp"))
            for f in files:
                m = re.fullmatch(r"(\d+)_(\d+)", f.stem)
                assert m, f.name
                im = Image.open(f).convert("RGB")
                sizes.append(im.size)
                X.append(np.asarray(im.resize((a.size, a.size), Image.BILINEAR), dtype=np.uint8))
                labels.append(cls); img_ids.append(int(m.group(1))); cell_ids.append(int(m.group(2)))
        print(cls, len(files), flush=True)
    sz = np.array(sizes)
    print("original crop sizes (w,h): median", np.median(sz, 0), "min", sz.min(0), "max", sz.max(0))
    np.savez_compressed(a.out, X=np.stack(X), label=np.array(labels), image_id=np.array(img_ids),
                        cell_id=np.array(cell_ids))
    print("saved", a.out, len(X))
