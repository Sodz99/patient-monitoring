#!/usr/bin/env bash
set -euo pipefail

SOURCE_DIR=${1:-"./chroma_db"}
BACKUP_DIR=${2:-"./backups"}
TIMESTAMP=$(date +%Y%m%d-%H%M%S)

mkdir -p "$BACKUP_DIR"
ARCHIVE="$BACKUP_DIR/chromadb-$TIMESTAMP.tar.gz"

tar -czf "$ARCHIVE" -C "$SOURCE_DIR" .

echo "Backup archived at $ARCHIVE"
