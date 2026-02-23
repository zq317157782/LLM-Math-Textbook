#!/usr/bin/env bash
# -------------------------------------------------
# Build LLM‑Math‑Textbook PDF using Pandoc + XeLaTeX
# -------------------------------------------------
set -e

# Ensure we are in the repository root
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Combine all markdown files under docs/ in logical order.
# The order is defined explicitly here to avoid alphabetical surprises.
FILES=(
    docs/00-requirements.md
    docs/01-outline.md
    docs/02-intro.md
    docs/03-probability.md
    docs/04-linear-algebra.md
    docs/05-activation-softmax.md
    docs/06-attention.md
    docs/07-multihead-attention.md
    docs/08-positional-encoding.md
    docs/09-transformer-layer.md
    docs/10-training-concept.md
    docs/11-summary-exercises.md
)

pandoc "${FILES[@]}" \
    --pdf-engine=xelatex \
    -V geometry:margin=1in \
    -V mainfont="DejaVu Serif" \
    -V fontsize=12pt \
    -V linkcolor=blue \
    --toc \
    -o LLM-Math-Textbook.pdf

echo "✅ PDF generated: LLM-Math-Textbook.pdf"
