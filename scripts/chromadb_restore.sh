#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <backup-archive.tar.gz> <restore-dir>"
  exit 1
fi

ARCHIVE="$1"
RESTORE_DIR="$2"

mkdir -p "$RESTORE_DIR"
tar -xzf "$ARCHIVE" -C "$RESTORE_DIR"

echo "Restored ChromaDB files to $RESTORE_DIR"
