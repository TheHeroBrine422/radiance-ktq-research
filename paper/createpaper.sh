#!/bin/bash
# createpaper.sh -- figures (fig/pdf + fig/png at 600 dpi) from the repo's data files, then the PDF (two pdflatex passes
# for the cross-references). Output: ktq-paper.pdf; log in build.log.
set -e
cd "$(dirname "$0")"
mkdir -p fig/pdf fig/png
python3 figs.py
for i in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error ktq-paper.tex > build.log 2>&1 || { echo "pdflatex failed, see build.log:"; grep -A3 "^!" build.log | head -20; exit 1; }; done
grep -q "undefined" build.log && echo "warning: undefined references (see build.log)"
echo "built $(pwd)/ktq-paper.pdf ($(pdfinfo ktq-paper.pdf | awk '/Pages/ {print $2}') pages)"
