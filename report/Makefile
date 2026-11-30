# Build the IEEE report: make -> main.pdf
# make figures   regenerates report/figures from results/ (needs make bench + make test first)
.PHONY: all figures clean
all: main.pdf

main.pdf: main.tex references.bib $(wildcard figures/*.png)
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

figures:
	../scripts/report_figures.sh

clean:
	latexmk -C
