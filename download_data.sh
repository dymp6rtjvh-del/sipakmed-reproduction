#!/usr/bin/env bash
# Download SIPaKMeD from the authors' site (~5.2 GB) and unpack what this project needs.
# Terms of use: cite Plissiti et al., ICIP 2018 (see README).
set -euo pipefail
B="https://www.cs.uoi.gr/~marina/SIPAKMED"
mkdir -p data/raw && cd data/raw
for f in Features_CELL.7z im_Superficial-Intermediate.7z im_Parabasal.7z im_Koilocytotic.7z im_Metaplastic.7z im_Dyskeratotic.7z; do
  if [ -f "$f" ]; then echo "$f already downloaded"; continue; fi
  echo "Downloading $f ..."
  curl -L --retry 3 -C - -o "$f.part" "$B/$f" && mv "$f.part" "$f"   # resumable; safe to re-run
done
cd ..
bsdtar -xf raw/Features_CELL.7z      # creates data/Features_CELL/
cd ..
python src/prepare_images.py --raw_dir data/raw --size 128 --out data/cells_128.npz
echo "Done. You can delete data/raw/ to free ~5 GB."
