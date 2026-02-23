# LLM‑Math‑Textbook

**A concise, mathematics‑focused textbook about large language models (LLMs).**

- **Target audience**: absolute beginners who want to understand the *probabilistic* and *linear‑algebra* foundations of LLMs.
- **Deliverables**: Markdown source (`docs/`), a printable PDF, and optional **pseudocode** snippets that illustrate the core concepts (soft‑max, attention, positional encoding, etc.).
- **No heavy engineering**: we deliberately avoid any heavy‑weight deep‑learning frameworks (no PyTorch, no TensorFlow). All code examples are written as *language‑agnostic pseudocode* (Python‑style) and can be run with only the standard library or NumPy for quick illustration.

## Repository layout
```
LLM-Math-Textbook/
│
├─ docs/               # All textbook chapters (Markdown + LaTeX)
│   ├─ 00-requirements.md
│   ├─ 01-outline.md
│   ├─ 02-intro.md
│   ├─ 03-probability.md
│   ├─ 04-linear-algebra.md
│   ├─ 05-attention.md
│   ├─ 06-positional-encoding.md
│   ├─ 07-transformer-layer.md
│   ├─ 08-training-concept.md
│   ├─ 09-finetuning-concept.md
│   └─ 10-deployment-concept.md
│
├─ extras/            # Optional pseudocode / NumPy demos (code‑optional)
│   └─ attention_demo.py
│
├─ images/            # PlantUML / Mermaid / Matplotlib diagrams
│
├─ scripts/          # Build scripts (PDF, HTML)
│   └─ build_book.sh
│
├─ .gitignore
├─ requirements.txt   # Only NumPy & Matplotlib for demos
└─ mkdocs.yml        # For HTML site generation (optional)
```

## How to build the PDF
```
cd LLM-Math-Textbook
./scripts/build_book.sh
```
The script runs `pandoc` with XeLaTeX, generates `LLM-Math-Textbook.pdf` at the repository root.

## License
CC‑BY‑4.0 – you are free to share and adapt with attribution.
