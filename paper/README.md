# InvRNA manuscript

Open `paper/proposal.pdf` for the preliminary final paper. The manuscript uses the five vector PDFs in `figures/`. PNG and SVG copies are included alongside them. The captions are in the manuscript and the accessibility descriptions are in `paper/Alt-text.txt`.

## Compile

From the repository root, run the following commands with a recent TeX Live installation.

    cd paper
    pdflatex -halt-on-error proposal.tex
    pdflatex -halt-on-error proposal.tex

In Overleaf, select `paper/proposal.tex` as the main document and choose pdfLaTeX. Compiling the paper requires no experiment runs or figure regeneration.

## Publication figures

| Paper figure | Filename stem |
| --- | --- |
| 1 | fig0_overview |
| 2 | fig1_problem |
| 3 | fig2_budget |
| 4 | fig3_advantage |
| 5 | fig4_method |

To regenerate Figures 2–5, run `python paper/source/figures.py` from the repository root. It reads the original tables under `csv/` and the existing `results/budget_taneda_28.json` for Figure 3a. It writes only figure assets. Figure 1 is preserved. The separate `run.py figures` command produces the older exploratory plots.

The figure script uses NumPy, Matplotlib, Liberation Sans, DejaVu Sans Mono, pdfLaTeX with TikZ, standalone and Latin Modern, and Poppler's pdftocairo. The editable training diagram is in `paper/source/method.tex`. It embeds `paper/source/decision-order.pdf` for panel a.

