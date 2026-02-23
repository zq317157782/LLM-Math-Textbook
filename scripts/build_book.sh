#!/usr/bin/env bash
# -------------------------------------------------
# Build LLM‑Math‑Textbook PDF using Pandoc (or pypandoc fallback)
# -------------------------------------------------
set -e

# Ensure we are in the repository root
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# List of markdown files in the correct order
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

# Try using native pandoc first
if command -v pandoc >/dev/null 2>&1; then
    pandoc "${FILES[@]}" \
        --pdf-engine=xelatex \
        -V geometry:margin=1in \
        -V mainfont="DejaVu Serif" \
        -V fontsize=12pt \
        -V linkcolor=blue \
        --toc \
        -o LLM-Math-Textbook.pdf
    echo "✅ PDF generated with native pandoc: LLM-Math-Textbook.pdf"
else
    echo "⚠️ pandoc not found, falling back to pypandoc (will download pandoc binary)"
    python3 - <<PY
import pypandoc, pathlib, sys
# Ensure pandoc binary is available; download if missing
try:
    pypandoc.get_pandoc_version()
except OSError:
    pypandoc.download_pandoc()

order = [
    '00-requirements.md','01-outline.md','02-intro.md','03-probability.md',
    '04-linear-algebra.md','05-activation-softmax.md','06-attention.md',
    '07-multihead-attention.md','08-positional-encoding.md','09-transformer-layer.md',
    '10-training-concept.md','11-summary-exercises.md'
]
# Concatenate files in the defined order
content = "\n\n".join(open(pathlib.Path('docs', f), encoding='utf-8').read() for f in order if pathlib.Path('docs', f).exists())
# Convert to PDF using pypandoc (pandoc binary will be auto‑downloaded)
output = pypandoc.convert_text(content, 'pdf', format='md', extra_args=['-V','geometry:margin=1in','-V','mainfont=DejaVu Serif','-V','fontsize=12pt','--toc'])
with open('LLM-Math-Textbook.pdf', 'wb') as f:
    f.write(output)
print('✅ PDF generated with pypandoc: LLM-Math-Textbook.pdf')
PY
fi
