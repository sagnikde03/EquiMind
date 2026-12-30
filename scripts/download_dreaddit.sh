#!/usr/bin/env bash
set -euo pipefail

# Downloads the official public Dreaddit stress dataset (Turcan & McKeown, 2019)
# into data/raw/dreaddit/ (gitignored). Source: Columbia University.

OUT_DIR="${1:-data/raw/dreaddit}"
ZIP_PATH="${OUT_DIR}.zip"
URL="http://www.cs.columbia.edu/~eturcan/data/dreaddit.zip"

mkdir -p "$(dirname "$OUT_DIR")" "$OUT_DIR"
echo "Downloading Dreaddit dataset from ${URL} ..."
curl -L --fail --max-time 90 -o "$ZIP_PATH" "$URL"
unzip -o "$ZIP_PATH" -d "$OUT_DIR"
rm -f "$ZIP_PATH"

echo "Extracted files in ${OUT_DIR}:"
ls -lh "$OUT_DIR"
