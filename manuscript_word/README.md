# Word version of the manuscript

CITISAIS asks for a Word file, so the paper is kept in LaTeX (`main.tex`) and converted to an
IEEE-style two-column `.docx` with these three scripts. Both versions come from the same source,
so text, numbers, tables and references stay identical.

| File | What it does |
| :--- | :--- |
| `tex2spec.py` | Reads `main.tex` plus LaTeX's own `main.aux` and `main.bbl` (so section, table, figure, equation and citation numbers match the PDF) and writes a layout spec, `spec.json`. |
| `build_docx.js` | Builds the Word file from the spec with [docx](https://www.npmjs.com/package/docx): US Letter, two columns, Times New Roman 10 pt, IEEE template margins, native Word equations, full-width Table II. |
| `postprocess.py` | Upright text inside equations, explicit bracket characters, no hyphenation in the title, headings and tables. |

## Rebuild after editing `main.tex`

```bash
# 1. Compile the LaTeX first: the converter needs the fresh main.aux and main.bbl
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex

# 2. Build the Word file (Python 3 with Pillow, Node.js 18+)
cd manuscript_word
npm install
npm run build        # writes ../Accuracy_Is_Not_Explanation_Quality_revised_blind.docx
```

The review mode follows the switch in `main.tex`: `\blindtrue` gives the anonymous author block and
the anonymised repository link, `\blindfalse` the named authors and the GitHub link. For a
camera-ready file, change the output name in `package.json`.

## Checking the result

Open the file in Word and look through it once. Word can break lines a little differently from the
LibreOffice render used here (6 pages), so after larger text edits a table may no longer fit at the
end of a column and leave a gap. The `PLACE` list near the top of the section loop in
`build_docx.js` moves a figure or table after a given paragraph; adjust it there, or simply drag
the table in Word.

The document properties (author, last modified by) are set to "Anonymous" for the blind version.
