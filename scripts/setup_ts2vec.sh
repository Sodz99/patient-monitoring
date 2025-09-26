#!/usr/bin/env bash
set -euo pipefail

TARGET_DIR="$(dirname "$0")/ts2vec"

if [ -d "$TARGET_DIR/.git" ]; then
  echo "TS2Vec repository already present at $TARGET_DIR"
  exit 0
fi

git clone https://github.com/zhihanyue/ts2vec.git "$TARGET_DIR"
