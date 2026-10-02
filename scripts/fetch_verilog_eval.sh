#!/usr/bin/env bash
# 下载 VerilogEval v2 (MIT License) 到 data/verilog-eval
set -euo pipefail
DEST="$(cd "$(dirname "$0")/.." && pwd)/data/verilog-eval"
if [ -d "$DEST" ]; then echo "already exists: $DEST"; exit 0; fi
git clone --depth 1 https://github.com/NVlabs/verilog-eval.git "$DEST"
echo "ok: $(ls "$DEST/dataset_spec-to-rtl" | grep -c _prompt.txt) spec-to-rtl problems"
