#!/usr/bin/env bash
# 下载 VerilogEval v2 (MIT License) 到 data/verilog-eval
# 固定到一个 commit：数据集本身就是实验条件，换版本要重新跑 check_env.py（devlog #5、#21）
set -euo pipefail
COMMIT=c498220d0a52248f8e3fdffe279075215bde2da6
DEST="${1:-$(cd "$(dirname "$0")/.." && pwd)/data/verilog-eval}"
if [ -e "$DEST" ]; then
  have="$(git -C "$DEST" rev-parse HEAD 2>/dev/null || echo none)"
  if [ "$have" != "$COMMIT" ]; then
    echo "error: $DEST exists but is at $have, expected $COMMIT; move it away and re-run" >&2
    exit 1
  fi
  echo "already exists at ${COMMIT:0:7}: $DEST"
  exit 0
fi
# 先下到临时目录，成功后再移过去，避免中途失败留下一个空仓库
TMP="$(mktemp -d "${DEST}.tmp.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
git init -q "$TMP"
git -C "$TMP" remote add origin https://github.com/NVlabs/verilog-eval.git
git -C "$TMP" fetch -q --depth 1 origin "$COMMIT"
git -C "$TMP" checkout -q FETCH_HEAD
mv "$TMP" "$DEST"
trap - EXIT
echo "ok: $(ls "$DEST/dataset_spec-to-rtl" | grep -c _prompt.txt) spec-to-rtl problems at ${COMMIT:0:7}"
