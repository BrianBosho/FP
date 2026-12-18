#!/usr/bin/env bash
# Publish docs/research/*.md to the FedProp Drive home (ResearchHub/fedprop) as Google Docs.
# Re-running updates the existing doc in place, so its link stays the same.
# Usage: scripts/docs/publish_research_docs.sh <file.md> "<subfolder, e.g. 03_ideas_and_directions>" "<Doc title>"
set -euo pipefail
PY=${PY:-/sharedscratch/bkipkiru/envs/fedprop-cu121/bin/python}
WS=${FEDPROP_DRIVE_WS:-"gdrive:ResearchHub/fedprop"}
md=$1; sub=$2; title=$3
tmp=$(mktemp -d); html="$tmp/$title.html"
"$PY" - "$md" "$html" <<'PY'
import sys, markdown
src = open(sys.argv[1], encoding="utf-8").read()
body = markdown.markdown(src, extensions=["tables", "fenced_code", "sane_lists"])
open(sys.argv[2], "w", encoding="utf-8").write(
    "<html><head><meta charset='utf-8'></head><body>" + body + "</body></html>")
PY
rclone copyto "$html" "$WS/$sub/$title.html" --drive-import-formats html --drive-export-formats html
rm -rf "$tmp"
rclone lsf "$WS/$sub" | grep -F "$title"
