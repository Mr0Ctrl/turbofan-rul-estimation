#!/usr/bin/env bash
# Download NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset
# Usage:
#   ./scripts/download_data.sh              # Downloads FD001 (default)
#   ./scripts/download_data.sh --all        # Downloads FD001 and FD002
#   ./scripts/download_data.sh --subset FD002
#   ./scripts/download_data.sh --force      # Re-download existing files

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RAW_DIR="${PROJECT_ROOT}/data/raw"

BASE_URL="https://raw.githubusercontent.com/mapr-demos/predictive-maintenance/master/notebooks/jupyter/Dataset/CMAPSSData"

SUBSET="FD001"
FORCE=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --all)
      SUBSET="all"
      shift
      ;;
    --subset)
      SUBSET="${2:-}"
      if [[ -z "$SUBSET" ]]; then
        echo "Error: --subset requires an argument (FD001, FD002, or all)." >&2
        exit 1
      fi
      shift 2
      ;;
    --force)
      FORCE=true
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--subset FD001|FD002|all] [--all] [--force]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      echo "Usage: $0 [--subset FD001|FD002|all] [--all] [--force]" >&2
      exit 1
      ;;
  esac
done

case "$SUBSET" in
  FD001)
    FILES=("train_FD001.txt" "test_FD001.txt" "RUL_FD001.txt")
    ;;
  FD002)
    FILES=("train_FD002.txt" "test_FD002.txt" "RUL_FD002.txt")
    ;;
  all|ALL)
    FILES=(
      "train_FD001.txt" "test_FD001.txt" "RUL_FD001.txt"
      "train_FD002.txt" "test_FD002.txt" "RUL_FD002.txt"
    )
    ;;
  *)
    echo "Error: Unsupported subset '$SUBSET'. Choose FD001, FD002, or all." >&2
    exit 1
    ;;
esac

mkdir -p "$RAW_DIR"

download_file() {
  local url="$1"
  local dest="$2"

  if command -v curl >/dev/null 2>&1; then
    curl -fSL --retry 3 --connect-timeout 15 -o "$dest" "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget -q --tries=3 --timeout=15 -O "$dest" "$url"
  else
    echo "Error: Neither curl nor wget is installed." >&2
    exit 1
  fi
}

echo "Target directory: ${RAW_DIR}"
for file in "${FILES[@]}"; do
  dest="${RAW_DIR}/${file}"
  if [[ -f "$dest" && "$FORCE" == false ]]; then
    echo "[SKIP] ${file} already exists (use --force to overwrite)."
    continue
  fi

  echo "[GET]  Downloading ${file}..."
  download_file "${BASE_URL}/${file}" "$dest"

  if [[ ! -s "$dest" ]]; then
    echo "Error: Downloaded file ${file} is empty." >&2
    rm -f "$dest"
    exit 1
  fi
  echo "[OK]   Saved ${file} ($(wc -l < "$dest") lines)"
done

echo "Done. Dataset files are ready in ${RAW_DIR}."
