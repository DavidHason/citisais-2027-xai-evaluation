"""Post-process the docx built by build_docx.js.

1. Upright (non-italic) text runs inside equations: ESD, PD, SENS, max, min.
2. Explicit round-bracket characters on OMML delimiters (an empty m:dPr means
   parentheses in Word, but some other renderers draw bars instead).
3. No automatic hyphenation in the title, the author block and the headings.
4. Repackage without folder entries.
"""
import re
import sys
import zipfile

src, dst = sys.argv[1], sys.argv[2]
TITLE_KEYS = ("Accuracy Is Not Explanation Quality", "Anonymous Author", "Affiliation withheld")


def no_hyphens(par, force=False):
    text = "".join(re.findall(r"<w:t(?: [^>]*)?>([^<]*)</w:t>", par))
    is_heading = 'w:val="Heading1"' in par or 'w:val="Heading2"' in par
    if not (force or is_heading or any(k in text for k in TITLE_KEYS)):
        return par
    if "<w:pPr>" in par:
        if "suppressAutoHyphens" in par:
            return par
        ppr = par[par.index("<w:pPr>"):par.index("</w:pPr>")]
        # schema order: pStyle, keepNext, keepLines, ..., suppressAutoHyphens comes before spacing/ind/jc
        anchor = next((t for t in ("<w:spacing", "<w:ind", "<w:jc", "<w:rPr") if t in ppr), None)
        new = ppr.replace(anchor, "<w:suppressAutoHyphens/>" + anchor, 1) if anchor else ppr + "<w:suppressAutoHyphens/>"
        return par.replace(ppr, new, 1)
    return re.sub(r"^(<w:p(?: [^>]*)?>)", r"\1<w:pPr><w:suppressAutoHyphens/></w:pPr>", par, count=1)


zin = zipfile.ZipFile(src)
zout = zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED)
for item in zin.infolist():
    if item.filename.endswith("/"):
        continue
    data = zin.read(item.filename)
    if item.filename == "word/document.xml":
        x = data.decode("utf8")
        x, n = re.subn(r"<m:r>(<m:t(?: xml:space=\"preserve\")?>(?:ESD|PD|SENS|max|min)</m:t>)",
                       r'<m:r><m:rPr><m:sty m:val="p"/></m:rPr>\1', x)
        print("upright math runs:", n)
        x, n = re.subn(r"<m:dPr/>", '<m:dPr><m:begChr m:val="("/><m:endChr m:val=")"/></m:dPr>', x)
        print("explicit round brackets:", n)
        x = re.sub(r"<w:p(?: [^>]*)?>(?:(?!</w:p>).)*?</w:p>", lambda m: no_hyphens(m.group(0)), x, flags=re.S)
        # no automatic hyphenation inside tables either (narrow cells wrap at word boundaries)
        x = re.sub(r"<w:tbl>.*?</w:tbl>", lambda t: re.sub(r"<w:p(?: [^>]*)?>(?:(?!</w:p>).)*?</w:p>",
                   lambda m: no_hyphens(m.group(0), force=True), t.group(0), flags=re.S), x, flags=re.S)
        print("paragraphs without hyphenation:", x.count("<w:suppressAutoHyphens/>"))
        data = x.encode("utf8")
    zout.writestr(item, data)
zout.close()
