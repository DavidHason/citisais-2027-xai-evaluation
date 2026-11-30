// Build an IEEE-conference-style two-column Word document from spec.json (made by tex2spec.py).
// Usage (from manuscript_word/): node build_docx.js spec.json out.docx   (needs: npm install)
const fs = require("fs");
const d = require("docx");

const [, , SPEC = "spec.json", OUT = "paper.docx"] = process.argv;
const spec = JSON.parse(fs.readFileSync(SPEC, "utf8"));

const FONT = "Times New Roman";
const PAGE = { size: { width: 12240, height: 15840 }, margin: { top: 1080, bottom: 1440, left: 900, right: 900, header: 720, footer: 720, gutter: 0 } };
const TEXT_W = 12240 - 900 - 900;          // 10440 twips = 7.25 in
const COL_GAP = 360;                        // 0.25 in
const COL_W = (TEXT_W - COL_GAP) / 2;       // 5040 twips = 3.5 in
const BODY = 20;                            // 10 pt (half-points)

// U+2060 (word joiner) after an opening absolute-value bar: invisible, and it stops renderers that allow
// a line break after "|" (LibreOffice, some PDF converters) from splitting the bar from its contents.
function glueBars(rs) {
  return rs.map((r, k) => {
    let t = "";
    for (let i = 0; i < r.t.length; i++) {
      t += r.t[i];
      if (r.t[i] !== "|") continue;
      let next = r.t[i + 1];
      if (next === undefined && k + 1 < rs.length) next = rs[k + 1].t[0];
      if (next !== undefined && !/[\s,.;:)\]}\/|]/.test(next)) t += "\u2060";
    }
    return Object.assign({}, r, { t });
  });
}

function runs(rs, base = {}) {
  return glueBars(rs).map((r) => new d.TextRun({
    text: r.t,
    font: FONT,
    size: base.size || BODY,
    italics: !!(r.i || base.i),
    bold: !!(r.b || base.b),
    smallCaps: !!(r.sc || base.sc),
    superScript: !!r.sup,
    subScript: !!r.sub,
  }));
}

function bodyPara(b) {
  return new d.Paragraph({
    alignment: d.AlignmentType.JUSTIFIED,
    indent: b.indent ? { firstLine: 202 } : undefined,
    spacing: { before: 0, after: 0 },
    children: runs(b.runs),
  });
}

function h1(num, rs) {
  const kids = [];
  if (num) kids.push(new d.TextRun({ text: num + ". ", font: FONT, size: BODY }));
  rs.forEach((r) => kids.push(new d.TextRun({ text: r.t, font: FONT, size: BODY, smallCaps: true, italics: !!r.i })));
  return new d.Paragraph({ heading: d.HeadingLevel.HEADING_1, alignment: d.AlignmentType.CENTER, keepNext: true, spacing: { before: 160, after: 80 }, children: kids });
}

function h2(num, rs) {
  return new d.Paragraph({
    heading: d.HeadingLevel.HEADING_2, keepNext: true, spacing: { before: 80, after: 40 },
    children: [new d.TextRun({ text: num + ". ", font: FONT, size: BODY, italics: true }), ...runs(rs, { i: true })],
  });
}

// ---------------------------------------------------------------- equations (native Word math)
const MR = (t) => new d.MathRun(t);
const SUB = (base, sub) => new d.MathSubScript({ children: base, subScript: sub });
const SUP = (base, sup) => new d.MathSuperScript({ children: base, superScript: sup });
function equationMath(id) {
  switch (id) {
    case "upsilon":
      return [SUB([MR("ϒ")], [MR("S")]), MR("=1−"),
        new d.MathFraction({
          numerator: [MR("ESD"), new d.MathRoundBrackets({ children: [SUB([MR("PD")], [MR("S")])] })],
          denominator: [MR("ESD"), new d.MathRoundBrackets({ children: [SUB([MR("PD")], [MR("∅")])] })],
        })];
    case "rho":
      return [MR("ρ=1−"),
        new d.MathFraction({
          numerator: [MR("6"), new d.MathSum({
            children: [SUP([new d.MathRoundBrackets({ children: [SUB([MR("R")], [MR("j")]), MR("−"), SUB([MR("S")], [MR("j")])] })], [MR("2")])],
            subScript: [MR("j=1")], superScript: [MR("p")],
          })],
          denominator: [MR("p"), new d.MathRoundBrackets({ children: [SUP([MR("p")], [MR("2")]), MR("−1")] })],
        })];
    case "sens":
      return [SUB([MR("SENS")], [MR("max")]), new d.MathRoundBrackets({ children: [MR("x")] }), MR("="),
        new d.MathLimitLower({ children: [MR("max")], limit: [MR("m=1,…,M")] }),
        MR("‖φ"), new d.MathRoundBrackets({ children: [MR("x+"), SUB([MR("δ")], [MR("m")])] }),
        MR("−φ"), new d.MathRoundBrackets({ children: [MR("x")] }), SUB([MR("‖")], [MR("2")])];
    case "ktau":
      return [SUB([MR("k")], [MR("τ")]), MR("="), MR("min"),
        new d.MathCurlyBrackets({ children: [MR("k∈"), new d.MathCurlyBrackets({ children: [MR("1,…,p")] }), MR(":"),
          new d.MathSum({ children: [SUB([MR("w")], [MR("(j)")])], subScript: [MR("j=1")], superScript: [MR("k")] }), MR("≥τ")] })];
    default:
      throw new Error("unknown equation " + id);
  }
}
function equationPara(b, width) {
  return new d.Paragraph({
    spacing: { before: 60, after: 60 },
    tabStops: [{ type: d.TabStopType.CENTER, position: Math.round(width / 2) }, { type: d.TabStopType.RIGHT, position: width }],
    children: [new d.TextRun({ children: [new d.Tab()], font: FONT, size: BODY }), new d.Math({ children: equationMath(b.id) }),
      new d.TextRun({ children: [new d.Tab(), "(" + b.num + ")"], font: FONT, size: BODY })],
  });
}

// ---------------------------------------------------------------- figures & tables
function figure(b) {
  const widthIn = b.frac * 3.5;
  const wPx = Math.round(widthIn * 96);
  const hPx = Math.round(wPx * b.px[1] / b.px[0]);
  return [
    new d.Paragraph({ alignment: d.AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 },
      children: [new d.ImageRun({ type: "png", data: fs.readFileSync(b.path), transformation: { width: wPx, height: hPx },
        altText: { title: "Figure " + b.num, description: b.caption.map((r) => r.t).join(""), name: "Figure " + b.num } })] }),
    new d.Paragraph({ alignment: d.AlignmentType.JUSTIFIED, spacing: { before: 0, after: 160 },
      children: [new d.TextRun({ text: "Fig. " + b.num + ". ", font: FONT, size: 16 }), ...runs(b.caption, { size: 16 })] }),
  ];
}

const NONE = { style: d.BorderStyle.NONE, size: 0, color: "FFFFFF" };
function rule(sz) { return { style: d.BorderStyle.SINGLE, size: sz, color: "000000" }; }

function tableWidths(b, total) {
  if (b.num === "I") return [960, 1810, 1810, 460];
  if (b.cols.every((c) => c.w)) {
    const s = b.cols.reduce((a, c) => a + c.w, 0);
    const ws = b.cols.map((c) => Math.round(c.w / s * total));
    ws[ws.length - 1] += total - ws.reduce((a, x) => a + x, 0);
    return ws;
  }
  if (b.full) return [2880, 1890, 1890, 1890, 1890];
  return [1460, 620, 620, 1880, 460];
}

function table(b) {
  const total = b.full ? TEXT_W : COL_W;
  const widths = tableWidths(b, total);
  const nRows = b.rows.length;
  const rows = b.rows.map((row, ri) => {
    let col = 0;
    const cells = row.cells.map((cell) => {
      const span = cell.span || 1;
      const w = widths.slice(col, col + span).reduce((a, x) => a + x, 0);
      const colAlign = cell.align || b.cols[col].align;
      const startCol = col + 1, endCol = col + span;
      col += span;
      const borders = { left: NONE, right: NONE, top: NONE, bottom: NONE };
      if (row.rule_top) borders.top = rule(8);
      if (row.rule_bottom) borders.bottom = rule(ri === nRows - 1 ? 8 : 4);
      if (row.cmid && row.cmid.some(([a, z]) => a <= startCol && endCol <= z)) borders.bottom = rule(4);
      return new d.TableCell({
        width: { size: w, type: d.WidthType.DXA },
        columnSpan: span > 1 ? span : undefined,
        borders,
        margins: { top: 15, bottom: 15, left: 45, right: 45 },
        verticalAlign: d.VerticalAlign.CENTER,
        children: [new d.Paragraph({
          alignment: colAlign === "c" ? d.AlignmentType.CENTER : d.AlignmentType.LEFT,
          spacing: { before: 0, after: 0 }, keepNext: ri < nRows - 1,
          children: runs(cell.runs, { size: 14 }),
        })],
      });
    });
    return new d.TableRow({ children: cells, cantSplit: true });
  });
  // caption lives inside the table (two borderless rows) so it can never be separated from it
  const capCell = (children, after) => new d.TableRow({ cantSplit: true, children: [new d.TableCell({
    width: { size: total, type: d.WidthType.DXA }, columnSpan: widths.length,
    borders: { left: NONE, right: NONE, top: NONE, bottom: NONE }, margins: { top: 0, bottom: 0, left: 0, right: 0 },
    children: [new d.Paragraph({ alignment: d.AlignmentType.CENTER, keepNext: true, spacing: { before: 0, after: after }, children })],
  })] });
  rows.unshift(capCell(runs(b.title, { size: 16, sc: true }), 60));
  rows.unshift(capCell([new d.TextRun({ text: "TABLE " + b.num, font: FONT, size: 16 })], 0));
  const out = [
    new d.Paragraph({ spacing: { before: 0, after: 0 }, keepNext: true, children: [new d.TextRun({ text: "", size: 12 })] }),
    new d.Table({
      width: { size: total, type: d.WidthType.DXA }, columnWidths: widths, layout: d.TableLayoutType.FIXED,
      alignment: d.AlignmentType.CENTER,
      borders: { top: NONE, bottom: NONE, left: NONE, right: NONE, insideHorizontal: NONE, insideVertical: NONE },
      rows,
    }),
  ];
  out.push(new d.Paragraph({ alignment: d.AlignmentType.JUSTIFIED, spacing: { before: 30, after: 140 },
    children: b.note ? runs(b.note, { size: 14, i: true }) : [new d.TextRun({ text: "", size: 8 })] }));
  return out;
}

// ---------------------------------------------------------------- assemble sections
// Placement overrides: move a float to just after another block, so floats land where they fit whole
// in a column (Word and LibreOffice keep our tables together, so a table that does not fit leaves a gap).
// Here the text about Fig. 3 fills the end of the page-3 column, then Fig. 2 and Table III follow.
const textOf = (b) => (b.runs || []).map((r) => r.t).join("").replace(/\u00a0/g, " ");
const PLACE = [
  { move: (b) => b.type === "figure" && String(b.num) === "2", after: (b) => b.type === "p" && textOf(b).startsWith("Fig. 3 explains") },
  { move: (b) => b.type === "table" && b.num === "III", after: (b) => b.type === "figure" && String(b.num) === "2" },
  { move: (b) => b.type === "figure" && String(b.num) === "3", after: (b) => b.type === "p" && textOf(b).startsWith("With exact SHAP (Fig. 4a") },
  { move: (b) => b.type === "table" && b.num === "IV", after: (b) => b.type === "p" && textOf(b).startsWith("Two California results") },
];
for (const rule of PLACE) {
  const i = spec.blocks.findIndex(rule.move);
  if (i < 0) continue;
  const [blk] = spec.blocks.splice(i, 1);
  const j = spec.blocks.findIndex(rule.after);
  spec.blocks.splice(j < 0 ? i : j + 1, 0, blk);
}

const titleSec = [];
const sections = [];
let current = [];
let deferred = [];
for (const b of spec.blocks) {
  switch (b.type) {
    case "title":
      {
        // balanced manual line breaks for the 24 pt title (falls back to plain wrapping if the title changes)
        const LINES = ["Accuracy Is Not Explanation Quality:", "Multi-Dimensional Quantitative Evaluation of",
          "SHAP and Partial Dependence on", "Glass-Box and Black-Box Regressors"];
        const parts = LINES.join(" ") === b.text.trim() ? LINES : [b.text];
        titleSec.push(new d.Paragraph({ alignment: d.AlignmentType.CENTER, spacing: { before: 0, after: 220 },
          children: parts.map((t, k) => new d.TextRun({ text: t, font: FONT, size: 48, break: k ? 1 : 0 })) }));
      }
      break;
    case "authors":
      b.lines.forEach((ln, k) => titleSec.push(new d.Paragraph({ alignment: d.AlignmentType.CENTER,
        spacing: { before: 0, after: k === b.lines.length - 1 ? 300 : 0 }, children: runs(ln, { size: k === 0 ? 22 : 20 }) })));
      break;
    case "abstract":
      current.push(new d.Paragraph({ alignment: d.AlignmentType.JUSTIFIED, indent: { firstLine: 202 }, spacing: { before: 0, after: 60 },
        children: [new d.TextRun({ text: "Abstract—", font: FONT, size: 18, bold: true, italics: true }), ...runs(b.runs, { size: 18, b: true })] }));
      break;
    case "keywords":
      current.push(new d.Paragraph({ alignment: d.AlignmentType.JUSTIFIED, indent: { firstLine: 202 }, spacing: { before: 0, after: 80 },
        children: [new d.TextRun({ text: "Index Terms—", font: FONT, size: 18, bold: true, italics: true }), ...runs(b.runs, { size: 18, b: true })] }));
      break;
    case "h1": current.push(h1(b.num, b.runs)); break;
    case "h2": current.push(h2(b.num, b.runs)); break;
    case "p":
      current.push(bodyPara(b));
      if (deferred.length) { deferred.forEach((x) => current.push(...x)); deferred = []; }
      break;
    case "equation": current.push(equationPara(b, COL_W)); break;
    case "figure": current.push(...figure(b)); break;
    case "table":
      if (b.full) {
        sections.push({ cols: 2, children: current });
        sections.push({ cols: 1, children: table(b) });
        current = [];
      } else if (current.length === 0) {
        deferred.push(table(b));   // never start a column section with a table (LibreOffice/Word may skip the page remainder)
      } else {
        current.push(...table(b));
      }
      break;
    case "references":
      current.push(h1(null, [{ t: "References" }]));
      b.items.forEach((it) => current.push(new d.Paragraph({
        alignment: d.AlignmentType.JUSTIFIED, indent: { left: 400, hanging: 400 }, spacing: { before: 0, after: 20 },
        tabStops: [{ type: d.TabStopType.LEFT, position: 400 }],
        children: [new d.TextRun({ text: "[" + it.num + "]", font: FONT, size: 16 }), new d.TextRun({ children: [new d.Tab()], font: FONT, size: 16 }), ...runs(it.runs, { size: 16 })],
      })));
      break;
    default:
      throw new Error("unknown block " + b.type);
  }
}
sections.push({ cols: 2, children: current });

const doc = new d.Document({
  creator: "Anonymous", lastModifiedBy: "Anonymous", title: "Accuracy Is Not Explanation Quality", description: "", subject: "", keywords: "",
  hyphenation: { autoHyphenation: true, hyphenationZone: 357, consecutiveHyphenLimit: 2 },
  styles: {
    default: {
      document: { run: { font: FONT, size: BODY, language: { value: "en-AU" } }, paragraph: { spacing: { before: 0, after: 0, line: 240, lineRule: d.LineRuleType.AUTO } } },
      heading1: { run: { font: FONT, size: BODY, color: "000000" }, paragraph: { alignment: d.AlignmentType.CENTER, spacing: { before: 160, after: 80 }, keepNext: true } },
      heading2: { run: { font: FONT, size: BODY, italics: true, color: "000000" }, paragraph: { spacing: { before: 80, after: 40 }, keepNext: true } },
    },
  },
  sections: [
    { properties: { page: PAGE, column: { count: 1 } }, children: titleSec },
    ...sections.map((s) => ({
      properties: { type: d.SectionType.CONTINUOUS, page: PAGE, column: s.cols === 2 ? { count: 2, space: COL_GAP, equalWidth: true } : { count: 1 } },
      children: s.children,
    })),
  ],
});

d.Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT, buf.length, "bytes"); });
