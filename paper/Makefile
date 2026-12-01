# make anon    -> double-blind submission PDF (default)
# make camera  -> non-anonymous build with authors, system name and AI disclosure
all: anon
assets:
	python3 make_assets.py
anon: assets
	pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex
camera: assets
	pdflatex -interaction=nonstopmode "\def\NONANON{1}\input{main}" && bibtex main && pdflatex -interaction=nonstopmode "\def\NONANON{1}\input{main}" && pdflatex -interaction=nonstopmode "\def\NONANON{1}\input{main}"
clean:
	rm -f main.aux main.bbl main.blg main.log main.out
