CITISAIS 2027 - Accuracy Is Not Explanation Quality (revised, November 2026)

1. Overleaf: New Project -> Upload Project -> upload main.tex, references.bib and the figures/ folder (or a zip of them).
2. Menu -> Compiler: pdfLaTeX; Main document: main.tex. Recompile (BibTeX runs automatically).
3. Review mode: line "\blindtrue" in main.tex builds the double-blind version (anonymous
   authors, anonymised repository link). Change it to "\blindfalse" for camera-ready
   (named authors + https://github.com/DavidHason/citisais-2027-xai-evaluation) and add
   the co-authors in the marked author block.
4. Blind version: 6 pages, US Letter. The anonymised mirror that \repolink points to is
   https://anonymous.4open.science/r/citisais-2027-xai-evaluation/ (refresh it after each push).
5. All four figures in figures/ are used (Fig. 1 is the pipeline diagram).
6. CITISAIS wants a Word file: after compiling, run "npm install" and "npm run build" in
   manuscript_word/ to regenerate Accuracy_Is_Not_Explanation_Quality_revised_blind.docx.
