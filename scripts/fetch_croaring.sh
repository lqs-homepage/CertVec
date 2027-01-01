#!/usr/bin/env bash
set -euo pipefail
DEST="$(cd "$(dirname "$0")/.." && pwd)/src/third_party/CRoaring"
mkdir -p "$DEST"
if [ -f "$DEST/roaring.c" ] && [ -f "$DEST/roaring.h" ]; then
  echo "CRoaring amalgamation already present in $DEST"
  exit 0
fi
VER="v4.1.0"
BASE="https://github.com/RoaringBitmap/CRoaring/releases/download/${VER}"
curl -fsSL "${BASE}/roaring.c" -o "$DEST/roaring.c"
curl -fsSL "${BASE}/roaring.h" -o "$DEST/roaring.h"
curl -fsSL "${BASE}/roaring.hh" -o "$DEST/roaring.hh"
echo "Fetched CRoaring ${VER} amalgamation into $DEST"
