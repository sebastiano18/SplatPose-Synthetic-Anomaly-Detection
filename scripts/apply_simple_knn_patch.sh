#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SUBMODULE_DIR="$ROOT_DIR/submodules/simple-knn"
PATCH_FILE="$ROOT_DIR/patches/simple-knn-float-max.patch"
SOURCE_FILE="$SUBMODULE_DIR/simple_knn.cu"

if [[ ! -f "$SOURCE_FILE" ]]; then
    echo "ERRORE: simple-knn non inizializzato. Eseguire git submodule update --init --recursive."
    exit 1
fi

if [[ ! -f "$PATCH_FILE" ]]; then
    echo "ERRORE: patch non trovata: $PATCH_FILE"
    exit 1
fi

if grep -q '^#include <float.h>$' "$SOURCE_FILE"; then
    echo "OK: correzione FLT_MAX già presente."
    exit 0
fi

if ! git -C "$SUBMODULE_DIR" apply --check "$PATCH_FILE"; then
    echo "ERRORE: patch non applicabile. Nessun file modificato."
    exit 1
fi

git -C "$SUBMODULE_DIR" apply "$PATCH_FILE"
echo "OK: correzione FLT_MAX applicata."
