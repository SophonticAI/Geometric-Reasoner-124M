# Building the collected edition

The Markdown in `bookends/`, `manuscripts/`, and `supplements/` is the source of the collected edition. The PDF is typeset in LaTeX, and the Word file is an editable copy for review. When text changes, apply the accepted edits to the Markdown and rebuild both editions.

The build uses Pandoc 3.13, Python with `python-docx`, and Tectonic 0.17. It uses STIX General and Menlo for the PDF and Times New Roman and Menlo for Word. Install those fonts so pagination remains consistent.

From the repository root:

```sh
python3 typesetting/build.py --work-dir /tmp/geometric-reasoner-edition --compile-pdf
```

The output directory contains `Geometric-Reasoner-124M.pdf`, `Geometric-Reasoner-124M.docx`, LaTeX source and figures, and an inventory of the compiled manuscripts. To generate only one format, pass `--formats latex` or `--formats docx`. The LaTeX source is portable together with its `figures/` directory.
