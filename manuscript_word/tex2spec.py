#!/usr/bin/env python3
"""Convert the IEEEtran manuscript (main.tex + main.aux + main.bbl) into a JSON layout spec
that build_docx.js turns into an IEEE two-column Word document.

Inline math becomes formatted text runs (italic variables, sub/superscripts, Unicode symbols);
the four display equations are emitted as IDs and built as native Word equations in JS.
Cross-references and citation numbers come from LaTeX's own .aux file, so numbering matches
the PDF exactly.
"""
import json
import re
import sys
from pathlib import Path

PAPER = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "spec.json")

tex = (PAPER / "main.tex").read_text()
# review mode follows the switch in main.tex (\blindtrue = double-blind, \blindfalse = camera-ready)
_mode = re.search(r"^\\blind(true|false)", tex, re.M)
BLIND = _mode is None or _mode.group(1) == "true"
REPO_BLIND = re.search(r"\\ifblind\s*\\newcommand\{\\repolink\}\{\\url\{([^}]*)\}", tex).group(1)
REPO_PUBLIC = re.search(r"\\else\s*\\newcommand\{\\repolink\}\{\\url\{([^}]*)\}", tex).group(1)
aux = (PAPER / "main.aux").read_text()
bbl = (PAPER / "main.bbl").read_text()

# ----------------------------------------------------------------------------- labels/cites
LABELS = {}
for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{(\\mbox\s*\{([^}]*)\}|[^{}]*)\}", aux):
    LABELS[m.group(1)] = m.group(3) if m.group(3) is not None else m.group(2)
BIB = {m.group(1): int(m.group(2)) for m in re.finditer(r"\\bibcite\{([^}]*)\}\{(\d+)\}", aux)}


def cite_text(keys):
    nums = sorted({BIB[k.strip()] for k in keys.split(",") if k.strip()})
    groups, start, prev = [], nums[0], nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
            continue
        groups.append((start, prev))
        start = prev = n
    groups.append((start, prev))
    parts = []
    for a, b in groups:
        if b - a >= 2:
            parts.append(f"[{a}]\u2013[{b}]")
        elif b == a + 1:
            parts += [f"[{a}]", f"[{b}]"]
        else:
            parts.append(f"[{a}]")
    return ", ".join(parts)


# ----------------------------------------------------------------------------- run helpers
def run(t, **st):
    r = {"t": t}
    for k in ("i", "b", "sc", "sup", "sub"):
        if st.get(k):
            r[k] = True
    return r


def merge(runs):
    out = []
    for r in runs:
        if not r["t"]:
            continue
        if out and {k: v for k, v in out[-1].items() if k != "t"} == {k: v for k, v in r.items() if k != "t"}:
            out[-1]["t"] += r["t"]
        else:
            out.append(dict(r))
    # collapse double spaces across runs
    for r in out:
        r["t"] = re.sub(r" {2,}", " ", r["t"])
    for a, b in zip(out, out[1:]):
        if a["t"].endswith(" ") and b["t"].startswith(" "):
            b["t"] = b["t"][1:]
    return [r for r in out if r["t"]]


def read_group(s, i):
    """s[i] == '{' -> return (content, index after closing brace)."""
    assert s[i] == "{", (s[i:i + 30])
    depth, j = 0, i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced braces: " + s[i:i + 60])


def read_arg(s, i):
    """Read one TeX argument (group or single token) starting at i (skipping spaces)."""
    while i < len(s) and s[i] == " ":
        i += 1
    if s[i] == "{":
        return read_group(s, i)
    if s[i] == "\\":
        m = re.match(r"\\([A-Za-z]+|.)", s[i:])
        return s[i:i + len(m.group(0))], i + len(m.group(0))
    return s[i], i + 1


ACCENTS = {('"', "u"): "\u00fc", ('"', "a"): "\u00e4", ('"', "o"): "\u00f6", ("'", "e"): "\u00e9",
           ("'", "E"): "\u00c9", ("'", "a"): "\u00e1", ('"', "U"): "\u00dc", ('"', "O"): "\u00d6"}

# ----------------------------------------------------------------------------- math mode
GREEK = {"alpha": "\u03b1", "beta": "\u03b2", "gamma": "\u03b3", "delta": "\u03b4", "varepsilon": "\u03b5",
         "epsilon": "\u03b5", "phi": "\u03c6", "rho": "\u03c1", "sigma": "\u03c3", "tau": "\u03c4",
         "mu": "\u03bc", "lambda": "\u03bb", "pi": "\u03c0", "theta": "\u03b8",
         "Delta": "\u0394", "Upsilon": "\u03d2", "Sigma": "\u03a3", "Phi": "\u03a6"}
OPS = {"=": "=", "<": "<", ">": ">", "+": "+", "-": "\u2212", "le": "\u2264", "leq": "\u2264", "ge": "\u2265",
       "geq": "\u2265", "in": "\u2208", "sim": "\u223c", "times": "\u00d7", "pm": "\u00b1", "approx": "\u2248"}
SYMS = {"emptyset": "\u2205", "dots": "\u2026", "ldots": "\u2026", "cdots": "\u22ef", "infty": "\u221e",
        "sum": "\u03a3", "|": "\u2016", "{": "{", "}": "}", "%": "%", ",": "\u2009", ";": " ", "!": "", " ": " ",
        "circ": "\u00b0", "prime": "\u2032"}
UPRIGHT_FUNCS = {"max", "min", "log", "exp", "arg"}


def mconv(s, st=None, rm=False):
    """Convert a math-mode string to runs. st: inherited style (sup/sub/i...)."""
    st = dict(st or {})
    out = []
    i = 0
    pending_space = False
    prev_kind = "other"

    def last_char():
        for r in reversed(out):
            if r["t"]:
                return r["t"][-1]
        return ""

    def emit(t, italic=False, upright_force=False, is_op=False, is_punct=False):
        nonlocal pending_space
        if is_op:
            lc = last_char()
            unary = (lc == "" or lc in "([{,\u2009=" or lc == " " and len(out) == 0)
            if unary or (out and out[-1]["t"].rstrip().endswith(tuple("=<>\u2264\u2265\u2208\u223c+\u2212\u00d7\u00b1"))):
                out.append(run(t, **{k: v for k, v in st.items() if k != "i"}))
            else:
                out.append(run(" " + t + " ", **{k: v for k, v in st.items() if k != "i"}))
            pending_space = False
            return
        if pending_space and not is_punct and last_char() not in "([{ " and last_char() != "":
            out.append(run(" ", **{k: v for k, v in st.items() if k != "i"}))
        pending_space = False
        s2 = dict(st)
        if italic and not rm and not upright_force:
            s2["i"] = True
        elif "i" in s2 and (rm or upright_force):
            s2.pop("i")
        out.append(run(t, **s2))

    while i < len(s):
        c = s[i]
        if c in " \n\t":
            if prev_kind == "sub":
                pending_space = True
            i += 1
            continue
        if c == "{":
            g, i = read_group(s, i)
            sub = mconv(g, st, rm)
            if pending_space and sub and last_char() not in "([{ " and last_char() != "":
                out.append(run(" "))
            pending_space = False
            prev_kind = "other"
            out += sub
            continue
        if c in "^_":
            arg, i = read_arg(s, i + 1)
            if arg == "\\circ":
                out.append(run("\u00b0", **{k: v for k, v in st.items() if k != "i"}))
                continue
            st2 = dict(st)
            st2["sup" if c == "^" else "sub"] = True
            out += mconv(arg, st2, rm)
            pending_space = False
            prev_kind = "sub"
            continue
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", s[i:])
            name = m.group(1)
            i += len(m.group(0))
            prev_kind = "cmd" if name.isalpha() else "other"
            if name in GREEK:
                emit(GREEK[name], italic=name[0].islower())
            elif name in OPS:
                emit(OPS[name], is_op=True)
            elif name in SYMS:
                emit(SYMS[name], is_punct=name in (",", ";", "!"))
            elif name in UPRIGHT_FUNCS:
                emit(name, upright_force=True)
            elif name in ("mathrm", "text", "operatorname", "textrm"):
                g, i = read_arg(s, i)
                if name == "text":
                    sub = conv(g, {k: v for k, v in st.items() if k != "i"})
                else:
                    sub = mconv(g, st, rm=True)
                if pending_space and last_char() not in "([{ " and last_char() != "":
                    out.append(run(" "))
                pending_space = False
                out += sub
            elif name == "mathbb":
                g, i = read_arg(s, i)
                emit({"R": "\u211d", "N": "\u2115", "Z": "\u2124"}.get(g, g))
            elif name == "mathcal":
                g, i = read_arg(s, i)
                emit(g, italic=True)
            elif name in ("hat", "widehat", "bar", "overline", "tilde"):
                g, i = read_arg(s, i)
                comb = {"hat": "\u0302", "widehat": "\u0302", "bar": "\u0304", "overline": "\u0304", "tilde": "\u0303"}[name]
                sub = mconv(g, st, rm)
                if sub:
                    sub[-1]["t"] += comb
                if pending_space and last_char() not in "([{ " and last_char() != "":
                    out.append(run(" "))
                pending_space = False
                out += sub
            elif name in ("left", "right", "big", "Big", "bigl", "bigr"):
                pass
            elif name == "frac":
                a, i = read_arg(s, i)
                b, i = read_arg(s, i)
                out += mconv(a, st, rm) + [run("/")] + mconv(b, st, rm)
            else:
                raise ValueError("unknown math command \\" + name + " in " + s)
            continue
        prev_kind = "other"
        if c.isalpha():
            emit(c, italic=True)
        elif c.isdigit() or c == ".":
            emit(c)
        elif c in "=<>+-":
            emit(OPS[c], is_op=True)
        elif c in ",;:":
            emit(c + (" " if i + 1 < len(s) and s[i + 1] in " \n" else ("\u2009" if c == "," and i + 1 < len(s) and s[i + 1] not in "}" else "")), is_punct=True)
        else:
            emit(c, is_punct=c in ")]|")
        i += 1
    return out


# ----------------------------------------------------------------------------- text mode
def conv(s, st=None):
    st = dict(st or {})
    out = []
    i = 0
    s = s.replace("\n", " ")
    while i < len(s):
        c = s[i]
        if c == "$":
            j = i + 1
            while s[j] != "$" or s[j - 1] == "\\":
                j += 1
            out += mconv(s[i + 1:j], st)
            i = j + 1
            continue
        if c == "~":
            out.append(run("\u00a0", **st))
            i += 1
            continue
        if c in "{}":
            if c == "{":
                g, i = read_group(s, i)
                out += conv(g, st)
            else:
                i += 1
            continue
        if s.startswith("---", i):
            out.append(run("\u2014", **st))
            i += 3
            continue
        if s.startswith("--", i):
            out.append(run("\u2013", **st))
            i += 2
            continue
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", s[i:])
            name = m.group(1)
            i += len(m.group(0))
            if name in ("textit", "emph"):
                g, i = read_arg(s, i)
                out += conv(g, {**st, "i": True})
            elif name == "textbf":
                g, i = read_arg(s, i)
                out += conv(g, {**st, "b": True})
            elif name == "textsc":
                g, i = read_arg(s, i)
                out += conv(g, {**st, "sc": True})
            elif name == "cite":
                g, i = read_arg(s, i)
                out.append(run(cite_text(g), **{k: v for k, v in st.items() if k not in ("sup", "sub")}))
            elif name == "ref":
                g, i = read_arg(s, i)
                out.append(run(LABELS[g], **st))
            elif name == "eqref":
                g, i = read_arg(s, i)
                out.append(run("(" + LABELS[g] + ")", **st))
            elif name == "url":
                g, i = read_arg(s, i)
                out.append(run(g, **st))
            elif name == "repolink":
                out.append(run(REPO_BLIND if BLIND else REPO_PUBLIC, **st))
            elif name in ("scriptsize", "footnotesize", "small", "normalsize", "noindent", "centering", "raggedright",
                          "arraybackslash", "balance"):
                pass
            elif name in ('"', "'"):
                g, i = read_arg(s, i)
                out.append(run(ACCENTS[(name, g)], **st))
            elif name in ("%", "$", "&", "_", "#", "{", "}"):
                out.append(run(name, **st))
            elif name == " ":
                out.append(run(" ", **st))
            elif name == ",":
                out.append(run("\u2009", **st))
            elif name in ("o", "O", "aa", "ae", "ss", "l"):
                out.append(run({"o": "\u00f8", "O": "\u00d8", "aa": "\u00e5", "ae": "\u00e6", "ss": "\u00df", "l": "\u0142"}[name], **st))
            elif name == "mbox":
                g, i = read_arg(s, i)
                out += conv(g, st)
            else:
                raise ValueError("unknown text command \\" + name + " near: " + s[max(0, i - 40):i + 20])
            continue
        out.append(run(c, **st))
        i += 1
    return out


def text_runs(s, st=None):
    return merge(conv(s.strip(), st))


# ----------------------------------------------------------------------------- tables & figures
def parse_colspec(spec):
    spec = re.sub(r"@\{[^}]*\}", "", spec)
    spec = re.sub(r">\{[^}]*\}", "", spec)
    cols = []
    i = 0
    while i < len(spec):
        c = spec[i]
        if c in "lcr":
            cols.append({"align": c, "w": None})
            i += 1
        elif c == "p":
            g, i = read_group(spec, i + 1)
            cols.append({"align": "l", "w": float(g.replace("cm", ""))})
        else:
            i += 1
    return cols



def parse_multicolumn(csrc):
    """Return (span, spec, content) if csrc starts with \\multicolumn, else None (brace-aware)."""
    csrc = csrc.strip()
    if not csrc.startswith("\\multicolumn"):
        return None
    i = len("\\multicolumn")
    n, i = read_group(csrc, i)
    spec, i = read_group(csrc, i)
    content, i = read_group(csrc, i)
    return int(n), spec, content

def parse_table(env, full):
    cap = re.search(r"\\caption\{", env)
    caption, _ = read_group(env, cap.end() - 1)
    label = re.search(r"\\label\{([^}]*)\}", env).group(1)
    tb = re.search(r"\\begin\{tabular\}\{", env)
    spec, k = read_group(env, tb.end() - 1)
    body = env[k:env.index("\\end{tabular}")]
    cols = parse_colspec(spec)
    rows, note = [], None
    pending_top = False
    after_bottom = False
    # split into row chunks on \\ (row terminator)
    chunks = re.split(r"\\\\", body)
    for ch in chunks:
        lines = ch.strip()
        if not lines:
            continue
        # leading rules
        while True:
            lines = lines.strip()
            if lines.startswith("\\toprule"):
                pending_top = True
                lines = lines[len("\\toprule"):]
            elif lines.startswith("\\midrule"):
                if rows:
                    rows[-1]["rule_bottom"] = True
                lines = lines[len("\\midrule"):]
            elif lines.startswith("\\bottomrule"):
                if rows:
                    rows[-1]["rule_bottom"] = True
                after_bottom = True
                lines = lines[len("\\bottomrule"):]
            elif lines.startswith("\\cmidrule"):
                m = re.match(r"\\cmidrule(\([a-z]*\))?\{(\d+)-(\d+)\}", lines)
                rows[-1].setdefault("cmid", []).append([int(m.group(2)), int(m.group(3))])
                lines = lines[m.end():]
            else:
                break
        if not lines.strip():
            continue
        cells_src = re.split(r"(?<!\\)&", lines)
        if after_bottom:
            note = text_runs(parse_multicolumn(cells_src[0])[2])
            continue
        cells = []
        for csrc in cells_src:
            csrc = csrc.strip()
            mc = parse_multicolumn(csrc)
            if mc:
                span, spec_, content = mc
                align = "c" if "c" in re.sub(r"@\{[^}]*\}", "", spec_) else "l"
                cells.append({"runs": text_runs(content), "span": span, "align": align})
            else:
                cells.append({"runs": text_runs(csrc), "span": 1, "align": None})
        row = {"cells": cells}
        if pending_top:
            row["rule_top"] = True
            pending_top = False
        rows.append(row)
    return {"type": "table", "label": label, "num": LABELS[label], "title": text_runs(caption),
            "full": full, "cols": cols, "rows": rows, "note": note}


def parse_figure(env):
    g = re.search(r"\\includegraphics\[width=([0-9.]*)\\columnwidth\]\{([^}]*)\}", env)
    frac = float(g.group(1) or 1.0)
    cap = re.search(r"\\caption\{", env)
    caption, _ = read_group(env, cap.end() - 1)
    label = re.search(r"\\label\{([^}]*)\}", env).group(1)
    from PIL import Image
    w, h = Image.open(PAPER / g.group(2)).size
    return {"type": "figure", "label": label, "num": LABELS[label], "path": str(PAPER / g.group(2)),
            "frac": frac, "px": [w, h], "caption": text_runs(caption)}


# ----------------------------------------------------------------------------- document walk
body = tex[tex.index("\\begin{abstract}"):tex.index("\\balance")]
abstract = body[len("\\begin{abstract}"):body.index("\\end{abstract}")]
kw = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", body, re.S).group(1)
main = body[body.index("\\end{IEEEkeywords}") + len("\\end{IEEEkeywords}"):]

floats = []


def stash_float(m):
    env = m.group(0)
    if env.startswith("\\begin{figure"):
        floats.append(parse_figure(env))
    else:
        floats.append(parse_table(env, full=env.startswith("\\begin{table*}")))
    return f"\n\n@@FLOAT{len(floats) - 1}@@\n\n"


main = re.sub(r"\\begin\{(figure|table\*?)\}.*?\\end\{\1\}", stash_float, main, flags=re.S)
EQS = []


def stash_eq(m):
    lab = re.search(r"\\label\{([^}]*)\}", m.group(0)).group(1)
    EQS.append({"type": "equation", "id": lab.split(":")[1], "num": LABELS[lab]})
    return f"@@EQ{len(EQS) - 1}@@"


main = re.sub(r"\\begin\{equation\}.*?\\end\{equation\}", stash_eq, main, flags=re.S)
main = re.sub(r"\\label\{[^}]*\}", "", main)

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
TITLE = re.sub(r"\s+", " ", re.search(r"\\title\{(.*?)\}\s*\n", tex, re.S).group(1)).strip()


def author_lines(blind):
    """Author block from the \\ifblind ... \\else ... \\fi branch that matches the review mode."""
    m = re.search(r"\\ifblind\s*\\author\{(.*?)\\else\s*\\author\{(.*?)\\fi", tex, re.S)
    block = m.group(1 if blind else 2)
    block = re.sub(r"(?m)%.*$", "", block)
    lines = []
    for name, aff in re.findall(r"\\IEEEauthorblockN\{([^}]*)\}\s*\\IEEEauthorblockA\{(.*?)\}\s*(?=\\and|\\IEEEauthorblockN|\}?\s*$)", block, re.S):
        if lines:
            lines.append([run(" ")])
        lines.append([run(name.strip())])
        for k, part in enumerate(re.split(r"\\\\", aff)):
            part = part.strip()
            italic = part.startswith("\\textit")
            part = re.sub(r"^\\textit\{(.*)\}$", r"\1", part).strip()
            if part:
                lines.append([run(part, i=italic)])
    return lines


blocks = [{"type": "title", "text": TITLE},
          {"type": "authors", "lines": author_lines(BLIND)},
          {"type": "abstract", "runs": text_runs(abstract)},
          {"type": "keywords", "runs": text_runs(kw)}]

sec_n, sub_n = 0, 0
tokens = re.split(r"(\\section\{[^}]*\}|\\subsection\{[^}]*\})", main)
for tok in tokens:
    m = re.match(r"\\(sub)?section\{([^}]*)\}", tok)
    if m:
        if m.group(1):
            sub_n += 1
            blocks.append({"type": "h2", "num": chr(64 + sub_n), "runs": text_runs(m.group(2))})
        else:
            sec_n += 1
            sub_n = 0
            blocks.append({"type": "h1", "num": ROMAN[sec_n - 1], "runs": text_runs(m.group(2))})
        continue
    for para in re.split(r"\n\s*\n", tok):
        para = para.strip()
        if not para:
            continue
        fm = re.fullmatch(r"@@FLOAT(\d+)@@", para)
        if fm:
            blocks.append(floats[int(fm.group(1))])
            continue
        indent = not para.startswith("\\noindent")
        parts = re.split(r"(@@EQ\d+@@)", para)
        first = True
        for part in parts:
            em = re.fullmatch(r"@@EQ(\d+)@@", part.strip())
            if em:
                blocks.append(EQS[int(em.group(1))])
                first = False
                continue
            if part.strip():
                blocks.append({"type": "p", "indent": indent and first, "runs": text_runs(part)})
            first = False

# ----------------------------------------------------------------------------- references
items = []
for m in re.finditer(r"\\bibitem\{([^}]*)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})", bbl, re.S):
    key, txt = m.group(1), m.group(2)
    txt = re.sub(r"\\BIBentry(ALT|STD)interwordspacing", "", txt)
    txt = re.sub(r"\\hskip[^\\]*\\relax", " ", txt)
    txt = txt.replace("\\relax", "")
    txt = txt.replace("\\newblock", " ").replace("``", "\u201c").replace("''", "\u201d")
    txt = re.sub(r"\s+", " ", txt).strip()
    items.append({"num": BIB[key], "runs": text_runs(txt)})
items.sort(key=lambda x: x["num"])
blocks.append({"type": "references", "items": items})

OUT.write_text(json.dumps({"blocks": blocks}, ensure_ascii=False, indent=1))
print("blocks", len(blocks), "floats", len(floats), "eqs", len(EQS), "refs", len(items))
for b in blocks:
    if b["type"] in ("h1", "h2"):
        print(b["type"], b["num"], "".join(r["t"] for r in b["runs"]))
