# A Stopped Release and a Successful Placement

Anonymous five-page English workshop manuscript, US Letter. This is a general submission draft. No affiliation, venue acceptance, copyright assignment or license is implied.

## Build

Use pdfLaTeX with Latin Modern, microtype, amsmath, graphics, xcolor, geometry, booktabs and hyperref from a standard TeX distribution. In Overleaf, import the ZIP and select main.tex as the root file, with pdfLaTeX as compiler. For a local build change to the directory containing main.tex and run twice.

```sh
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
```

References are typeset by references.tex. The vector chart is in trace.tex. Six study snapshots are included in figures/. No BibTeX, external style file, internet access, Python environment or robot is required to compile.

## Evidence and submission

The companion repository provides relative capture times, stage summaries, luma-change percentages and scripts for the comparison. The numerical analysis is separate from the TeX build. The main experiment is one supervised episode and the algorithm comparison is retrospective. All figures are from the task or its data. The selected frames include an indoor setting. Review the image content, anonymization, disclosure requirements for AI-assisted writing, permissions and the target venue template before sharing. No individual or institution is named in the manuscript.
