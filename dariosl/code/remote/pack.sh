#!/bin/bash
# Paczka na maszyne CPU: kod, konfiguracje, manifesty, siatki, tokenizer odniesienia v0.1 (ref/v01) i sumy sha256.
# Uzycie: remote/pack.sh [WYJSCIE=dist]   (zmienna V01_DIR: katalog z tokenizer.json v0.1)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-dist}"
V01_DIR="${V01_DIR:?ustaw V01_DIR: katalog z tokenizer.json v0.1}"
STAMP=$(date +%Y%m%d)
NAME="tokenizer-v02-pack-${STAMP}"
STAGE=$(mktemp -d)/"$NAME"
mkdir -p "$STAGE/ref/v01" "$OUT"
OUT=$(cd "$OUT" && pwd)

SHA=$(shasum -a 256 "$V01_DIR/tokenizer.json" | cut -d' ' -f1)
case "$SHA" in 7681a765*) ;; *) echo "tokenizer v0.1 ma sha $SHA, oczekiwano 7681a765..."; exit 1;; esac
cp "$V01_DIR/tokenizer.json" "$V01_DIR/config.json" "$STAGE/ref/v01/"

cp -R src configs remote tests "$STAGE/"
cp pyproject.toml uv.lock LICENSE "$STAGE/"
mkdir -p "$STAGE/data"
cp data/manifest.json "$STAGE/data/"
[ -f data/manifest_v02.json ] && cp data/manifest_v02.json "$STAGE/data/" || true
find "$STAGE" -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
find "$STAGE" -name '*.pyc' -delete 2>/dev/null || true
rm -rf "$STAGE/remote/__pycache__"

( cd "$(dirname "$STAGE")" && COPYFILE_DISABLE=1 tar czf "$OUT/$NAME.tgz" "$NAME" )
( cd "$OUT" && shasum -a 256 "$NAME.tgz" | tee "$NAME.tgz.sha256" )
ls -l "$OUT/$NAME.tgz"
echo "zawartosc:"; tar tzf "$OUT/$NAME.tgz" | sed -n '1,12p'; echo "..."; tar tzf "$OUT/$NAME.tgz" | wc -l
