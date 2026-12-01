all: poster.pdf

poster.pdf: poster.tex beamerthemegemini.sty beamercolorthemeuaf.sty logos/* tikz/*.tex figs/*.pdf figs/*.png
	lualatex -interaction=nonstopmode -halt-on-error poster.tex

.PHONY: clean

clean:
	@rm -f *~ *.out *.aux *.log *.nav *.snm *.toc *.vrb *.synctex.gz
