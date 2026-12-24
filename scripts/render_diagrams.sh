#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Regenerate the committed diagrams (requires Graphviz) and charts (requires matplotlib).
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/diagrams.py                                   # fixed node positions, rendered with neato -n2
for name in pipeline deployment methods; do
  neato -n2 -Tsvg "docs/diagrams/$name.dot" -o "docs/figures/$name.svg" 2>/dev/null
  neato -n2 -Gdpi=150 -Tpng "docs/diagrams/$name.dot" -o "docs/figures/$name.png" 2>/dev/null
done
dot -Tsvg docs/diagrams/evaluation.dot -o docs/figures/evaluation.svg
dot -Gdpi=150 -Tpng docs/diagrams/evaluation.dot -o docs/figures/evaluation.png
python scripts/make_figures.py
