#!/usr/bin/env python3
"""Lab8 report: global convexity tests.

Reads the output of lab8.cs (<p>_local_optima.csv, <p>_best_ever.csv) and TSPA.csv / TSPB.csv, checks the results
independently (objectives, local optimality, similarities), draws the 12 charts (charts/*.png), computes the
correlation coefficients (correlations.csv) and writes report.pdf.

Requires: numpy, matplotlib, reportlab.   Usage: python lab8_report.py
"""
import csv
import html
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle, XPreformatted)

HERE = Path(__file__).resolve().parent
CHARTS = HERE / "charts"
INSTANCES = ["TSPA", "TSPB"]
VERSIONS = {"avg": "average similarity", "best1000": "similarity to best_of_1000",
            "bestever": "similarity to best_ILS"}
MEASURES = {"edges": "common edges", "nodes": "common selected nodes"}
COLUMNS = {("avg", "edges"): "EdgesAvg", ("avg", "nodes"): "NodesAvg",
           ("best1000", "edges"): "EdgesBest1000", ("best1000", "nodes"): "NodesBest1000",
           ("bestever", "edges"): "EdgesBestEver", ("bestever", "nodes"): "NodesBestEver"}

AUTHORS = "Paweł Charkiewicz 160288, Piotr Franc 160306"
SOURCE_URL = "https://github.com/CodeSencor/evolutionary-computation"

PSEUDO_INTRO = (
    "Notation: n = number of nodes, N = ⌈n/2⌉ = number of nodes in a solution, d(a, b) = Euclidean distance "
    "rounded to the nearest integer, f = objective = cycle length + sum of the costs of the selected nodes "
    "(lower is better).")
PSEUDOCODE = {
    "Experiment": """\
optima = [GreedyLocalSearch(RandomSolution()) for i = 1 … 1000]
best_of_1000 = the local optimum with the lowest f
best_ILS     = the best ILS solution of Lab6 (perturbation sizes 8 × 11, then 20)
for every local optimum x in optima:
    average_similarity(x) = average of Similarity(x, y) over all other 999 local optima y
    sim_best_of_1000(x)   = Similarity(x, best_of_1000)     (best_of_1000 itself excluded from its chart)
    sim_best_ILS(x)       = Similarity(x, best_ILS)
for every version and both measures: chart f(x) vs. similarity, Pearson correlation coefficient""",
    "Similarity (two measures)": """\
common edges(x, y) = |{edges of x} ∩ {edges of y}|      (undirected edges of the cycles, 0 … N)
common nodes(x, y) = |{nodes of x} ∩ {nodes of y}|      (selected nodes, 0 … N)""",
    "RandomSolution (Lab1)": """\
repeat N times: draw a random node until it is not used yet, append it to the cycle
(one generator with seed 42 for all 1000 solutions)""",
    "GreedyLocalSearch (Lab3)": """\
Neighbourhood: node exchange (selected ↔ not selected node) + two-edges exchange (2-opt)
repeat
    shuffle the list of node exchanges and the list of two-edges exchanges
    browse the moves, at every step taking the next move from a randomly chosen list (coin toss)
    apply the first move with Δ < 0
until no move with Δ < 0 exists (local optimum)""",
}

# ---- loading and checking ------------------------------------------------------------------------------


def load_instance(name):
    rows = np.array([list(map(int, line.split(";"))) for line in (HERE / f"{name}.csv").read_text().split()])
    d = np.hypot(*(rows[:, None, :2] - rows[None, :, :2]).transpose(2, 0, 1))
    return np.rint(d).astype(np.int64), rows[:, 2]  # rint = round half to even, as C# Math.Round


def objective(t, dist, cost):
    return int(dist[t, np.roll(t, -1)].sum() + cost[t].sum())


def is_local_optimum(t, dist, cost):
    m, prev, nxt = len(t), np.roll(t, 1), np.roll(t, -1)
    unused = np.setdiff1d(np.arange(len(cost)), t)
    exchange = (dist[prev][:, unused] + dist[nxt][:, unused] + cost[unused]
                - (dist[prev, t] + dist[t, nxt] + cost[t])[:, None])
    two_edges = dist[t][:, t] + dist[nxt][:, nxt] - dist[t, nxt][:, None] - dist[t, nxt][None, :]
    i, j = np.triu_indices(m, k=2)
    keep = ~((i == 0) & (j == m - 1))
    return exchange.min() >= 0 and two_edges[i[keep], j[keep]].min() >= 0


def similarity_matrices(tours, n):
    """All pairwise (common edges, common nodes) at once, from incidence matrices."""
    nodes = np.zeros((len(tours), n), dtype=np.int32)
    edges = np.zeros((len(tours), n * n), dtype=np.int32)
    for k, t in enumerate(tours):
        nodes[k, t] = 1
        a, b = t, np.roll(t, -1)
        edges[k, np.minimum(a, b) * n + np.maximum(a, b)] = 1
    return edges @ edges.T, nodes @ nodes.T


def analyse(instance):
    """Checks the C# output and returns everything the charts and the report need."""
    dist, cost = load_instance(instance)
    with open(HERE / f"{instance.lower()}_local_optima.csv") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    with open(HERE / f"{instance.lower()}_best_ever.csv") as f:
        be = next(csv.DictReader(f, delimiter=";"))
    tours = [np.array(r["Nodes"].split(), dtype=int) for r in rows]
    best_ever = np.array(be["Nodes"].split(), dtype=int)
    k, m = len(tours), (len(cost) + 1) // 2

    obj = np.array([objective(t, dist, cost) for t in tours])
    assert all(len(set(t)) == len(t) == m for t in tours), "wrong number of nodes / repeated node"
    assert np.array_equal(obj, [int(r["Objective"]) for r in rows]), "objective mismatch"
    assert objective(best_ever, dist, cost) == int(be["Objective"]), "best_ever objective mismatch"
    assert all(is_local_optimum(t, dist, cost) for t in tours), "not all solutions are local optima"

    edges, nodes = similarity_matrices(tours + [best_ever], len(cost))
    b = int(obj.argmin())
    sims = {("best1000", "edges"): edges[b, :k], ("best1000", "nodes"): nodes[b, :k],
            ("bestever", "edges"): edges[k, :k], ("bestever", "nodes"): nodes[k, :k],
            ("avg", "edges"): (edges[:k, :k].sum(1) - m) / (k - 1),
            ("avg", "nodes"): (nodes[:k, :k].sum(1) - m) / (k - 1)}
    # the good solution itself is left out of its chart
    keep = {"best1000": np.arange(k) != b, "avg": np.ones(k, bool),
            "bestever": (edges[k, :k] < m) | (nodes[k, :k] < m)}

    result = {"obj": obj, "n": len(cost), "m": m, "best1000": int(obj[b]), "bestever": int(be["Objective"]), "charts": {}}
    for (version, measure), column in COLUMNS.items():
        mask = keep[version]
        x, y = obj[mask].astype(float), sims[(version, measure)][mask].astype(float)
        from_csv = np.array([float(r[column]) for r, ok in zip(rows, mask) if ok])
        assert np.allclose(from_csv, y, atol=1e-3), f"{column} mismatch"
        result["charts"][(version, measure)] = (x, y, float(np.corrcoef(x, y)[0, 1]))
    print(f"{instance}: {k} local optima checked, best_of_1000 {result['best1000']}, best_ILS {result['bestever']}")
    return result


# ---- charts --------------------------------------------------------------------------------------------

SERIES, FIT, TEXT, MUTED, GRID = "#2a78d6", "#6b6a64", "#2b2a27", "#8a897f", "#e4e3dc"


def draw_chart(path, x, y, r, title, ylabel):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)

    ax.scatter(x, y, s=8, color=SERIES, alpha=0.45, linewidths=0)
    slope, intercept = np.polyfit(x, y, 1)
    ends = np.array([x.min(), x.max()])
    ax.plot(ends, slope * ends + intercept, color=FIT, linewidth=1.4, linestyle="--")

    ax.set_title(title, fontsize=9.5, color=TEXT, loc="left")
    ax.text(0.98, 0.95, f"r = {r:.3f}", transform=ax.transAxes, ha="right", va="top", fontsize=9, color=TEXT,
            bbox=dict(facecolor="white", edgecolor=GRID, boxstyle="round,pad=0.3"))
    ax.set_xlabel("objective function", fontsize=8.5, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=8.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def chart_title(version, res):
    ref = {"best1000": f" ({res['best1000']})", "bestever": f" ({res['bestever']})", "avg": ""}[version]
    return VERSIONS[version] + ref


# ---- PDF -----------------------------------------------------------------------------------------------

# DejaVu (shipped with matplotlib) has ł, Δ, ⌈ ⌉, ↔, which the built-in PDF fonts lack
_FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for _name, _file in (("DejaVu", "DejaVuSans.ttf"), ("DejaVu-Bold", "DejaVuSans-Bold.ttf"),
                     ("DejaVuMono", "DejaVuSansMono.ttf")):
    pdfmetrics.registerFont(TTFont(_name, str(_FONTS / _file)))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu", boldItalic="DejaVu-Bold")

MARGIN = 2 * cm
FRAME_W = A4[0] - 2 * MARGIN
_ss = getSampleStyleSheet()


def _style(name, parent, **kw):
    kw.setdefault("fontName", "DejaVu")
    return ParagraphStyle(name, parent=_ss[parent], **kw)


H1 = _style("h1", "Heading1", fontName="DejaVu-Bold")
H2 = _style("h2", "Heading2", fontName="DejaVu-Bold")
H3 = _style("h3", "Heading3", fontName="DejaVu-Bold", fontSize=11)
BODY = _style("body", "BodyText", fontSize=9.5, leading=13)
CELL = _style("cell", "BodyText", fontSize=8.5, leading=10.5, alignment=TA_RIGHT)
CELL_L = _style("cell_l", "BodyText", fontSize=8.5, leading=10.5)
CELL_C = _style("cell_c", "BodyText", fontSize=8.5, leading=10.5, alignment=TA_CENTER)
MONO = _style("mono", "Code", fontName="DejaVuMono", fontSize=7.3, leading=9.5,
              backColor=colors.HexColor("#f6f6f6"), borderPadding=4, spaceBefore=4, spaceAfter=8)
esc = html.escape


def table(data, first_col_w, header_rows=1):
    rest = (FRAME_W - first_col_w) / (len(data[0]) - 1)
    t = Table(data, colWidths=[first_col_w] + [rest] * (len(data[0]) - 1), repeatRows=header_rows)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
                           ("BACKGROUND", (0, 0), (-1, header_rows - 1), colors.HexColor("#f2f2f2")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    return t


def optima_table(res):
    head = ["", "Local optima: avg", "min", "max", "best_of_1000", "best_ILS"]
    data = [[Paragraph(f"<b>{h}</b>", CELL_L if not h else CELL) for h in head]]
    for inst in INSTANCES:
        o = res[inst]["obj"]
        data.append([Paragraph(f"<b>{inst}</b>", CELL_L)] + [Paragraph(v, CELL) for v in (
            f"{o.mean():.2f}", str(o.min()), str(o.max()), str(res[inst]["best1000"]), str(res[inst]["bestever"]))])
    return table(data, 60)


def correlation_table(res):
    head = [Paragraph("<b>Version / measure</b>", CELL_L)]
    for inst in INSTANCES:
        head += [Paragraph(f"<b>{inst}</b>", CELL_C), ""]
    sub = [""] + [Paragraph(f"<b>{h}</b>", CELL) for _ in INSTANCES for h in ("mean similarity", "r")]
    data = [head, sub]
    for version in VERSIONS:
        for measure in MEASURES:
            line = [Paragraph(esc(f"{VERSIONS[version]}, {MEASURES[measure]}"), CELL_L)]
            for inst in INSTANCES:
                _, y, r = res[inst]["charts"][(version, measure)]
                line += [Paragraph(f"{y.mean():.2f}", CELL), Paragraph(f"<b>{r:.3f}</b>", CELL)]
            data.append(line)
    t = table(data, 190, header_rows=2)
    t.setStyle(TableStyle([("SPAN", (0, 0), (0, 1)), ("SPAN", (1, 0), (2, 0)), ("SPAN", (3, 0), (4, 0)),
                           ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#f2f2f2"))]))
    return t


def chart_page(inst, res):
    """6 charts of one instance: rows = similarity versions, columns = measures."""
    w = FRAME_W / 2 - 4
    h = w * 3.6 / 5.2
    grid = [[Image(str(CHARTS / f"{inst.lower()}_{v}_{m}.png"), width=w, height=h) for m in MEASURES]
            for v in VERSIONS]
    t = Table(grid, colWidths=[FRAME_W / 2] * 2)
    t.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    return [PageBreak(), Paragraph(f"Charts – instance {inst}", H2),
            Paragraph("x-axis: objective of the local optimum, y-axis: similarity (left: common edges, right: "
                      f"common selected nodes, of N = {res[inst]['m']}); dashed line: least-squares fit.", BODY),
            Spacer(1, 4), t]


def conclusions(res):
    """Every sentence is built from the data and included only when its condition holds."""
    out = []
    rs = {(i, v, m): res[i]["charts"][(v, m)][2] for i in INSTANCES for v in VERSIONS for m in MEASURES}
    lo, hi = min(rs.values()), max(rs.values())

    # 1. sign and strength of the correlation
    if hi < 0:
        out.append(f"All 12 correlation coefficients are negative (from {lo:.3f} to {hi:.3f}). On both instances "
                   "and for both similarity measures, local optima with a better (lower) objective are on average "
                   "more similar to the good solutions and to the other local optima, i.e. the instances show "
                   f"global convexity. The relation is far from deterministic: r² ≤ {lo ** 2:.2f}, so the objective "
                   "accounts for less than half of the variance of the similarity, and local optima with the same "
                   "objective differ considerably in their similarity.")

    # 2. similarity compared with two random solutions
    n, m = res[INSTANCES[0]]["n"], res[INSTANCES[0]]["m"]
    rnd_nodes, rnd_edges = m * m / n, 2 * m * m / (n * (n - 1))
    pairs = {i: {meas: res[i]["charts"][("avg", meas)][1].mean() for meas in MEASURES} for i in INSTANCES}
    if all(pairs[i]["nodes"] > rnd_nodes and pairs[i]["edges"] > rnd_edges for i in INSTANCES):
        shared = "; ".join(f"{i}: {pairs[i]['nodes']:.1f} nodes and {pairs[i]['edges']:.1f} edges" for i in INSTANCES)
        out.append(f"For reference, two random solutions ({m} of {n} nodes in a random order) share on average "
                   f"{m}²/{n} = {rnd_nodes:.1f} nodes and 2·{m}²/({n}·{n - 1}) ≈ {rnd_edges:.2f} edges. Two local "
                   f"optima share on average much more ({shared}). An edge can be common only when both its end "
                   "nodes are common, so the numbers of common edges and common nodes are not directly comparable.")

    # 3. which version correlates the most / the least (only when the same on both instances)
    for meas in MEASURES:
        strongest = {min(VERSIONS, key=lambda v: rs[(i, v, meas)]) for i in INSTANCES}
        weakest = {max(VERSIONS, key=lambda v: rs[(i, v, meas)]) for i in INSTANCES}
        parts = []
        if len(strongest) == 1:
            parts.append(f"the strongest correlation (the largest |r|) is the {VERSIONS[strongest.pop()]}")
        if len(weakest) == 1:
            parts.append(f"the weakest is the {VERSIONS[weakest.pop()]}")
        if parts:
            out.append(f"For {MEASURES[meas]}, on both instances " + " and ".join(parts) + ".")

    # 4. shared edges with the two good solutions
    to_best = {i: res[i]["charts"][("best1000", "edges")][1].mean() for i in INSTANCES}
    to_ils = {i: res[i]["charts"][("bestever", "edges")][1].mean() for i in INSTANCES}
    if all(to_ils[i] > to_best[i] for i in INSTANCES):
        out.append("The local optima share on average more edges with best_ILS than with best_of_1000 ("
                   + "; ".join(f"{i}: {to_ils[i]:.1f} vs {to_best[i]:.1f}" for i in INSTANCES) + ").")

    # 5. link to the previous assignments
    if hi < 0:
        out.append("These results are consistent with the previous assignments, where ILS (Lab6) and LNS (Lab7), "
                   "which search close to the current good solution, gave better results than MSLS with independent "
                   "random starts.")
    return "<br/><br/>".join(out)


def build_pdf(res, out):
    longest = max(len(line) for v in PSEUDOCODE.values() for line in v.splitlines())
    mono = ParagraphStyle("mono_fit", parent=MONO, fontSize=min(8.0, FRAME_W / (0.602 * longest)))
    mono.leading = mono.fontSize * 1.3
    story = [Paragraph("Global convexity tests", H1), Paragraph(esc(AUTHORS), H2),
             Paragraph("For each instance 1000 local optima are generated from random solutions with the greedy "
                       "local search. For each of them its similarity (common edges or common selected nodes) to "
                       "a very good solution, or the average similarity to all other local optima, is compared with "
                       "its objective value. As the good solution: (1) best_of_1000 = the best of the 1000 local "
                       "optima, (2) best_ILS = the best solution of the best method so far (ILS, Lab6). "
                       "2 instances × 3 versions × 2 measures = 12 charts, each with the Pearson correlation "
                       "coefficient.", BODY),
             Paragraph("Pseudocode", H2), Paragraph(esc(PSEUDO_INTRO), BODY)]
    for title, code in PSEUDOCODE.items():
        story.append(KeepTogether([Paragraph(esc(title), H3), XPreformatted(esc(code), mono)]))
    story += [Paragraph("Results", H2),
              Paragraph("Objective values of the 1000 local optima and of the two good solutions.", BODY),
              optima_table(res), Spacer(1, 8),
              KeepTogether([
                  Paragraph("Mean similarity and the Pearson correlation coefficient r between the objective and the "
                            "similarity (negative r = better solutions are more similar). The good solution itself "
                            "is not included in its own chart.", BODY),
                  correlation_table(res)]), Spacer(1, 6),
              Paragraph('<font color="#1a7f37"><b>Checked independently by the report script: all 2000 solutions '
                        'are valid local optima of the greedy local search neighbourhood, the objectives and all '
                        'similarities match the program output.</b></font>', BODY)]
    for inst in INSTANCES:
        story += chart_page(inst, res)
    story += [PageBreak(), Paragraph("Conclusions", H2), Paragraph(conclusions(res), BODY), Spacer(1, 12),
              Paragraph(f'Source code: <a href="{SOURCE_URL}" color="blue">{SOURCE_URL}</a>', BODY)]

    def page_number(canvas, doc):
        canvas.setFont("DejaVu", 8)
        canvas.drawRightString(A4[0] - MARGIN, 1.2 * cm, str(doc.page))

    SimpleDocTemplate(str(out), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN,
                      bottomMargin=MARGIN, title="Global convexity tests", author=AUTHORS
                      ).build(story, onFirstPage=page_number, onLaterPages=page_number)


# ---- main ----------------------------------------------------------------------------------------------


def main():
    CHARTS.mkdir(exist_ok=True)
    res = {inst: analyse(inst) for inst in INSTANCES}

    rows = [("Instance", "Version", "Measure", "Points", "Pearson_r")]
    for inst in INSTANCES:
        for (version, measure), (x, y, r) in res[inst]["charts"].items():
            draw_chart(CHARTS / f"{inst.lower()}_{version}_{measure}.png", x, y, r,
                       f"{inst}: {chart_title(version, res[inst])}\nsimilarity = number of {MEASURES[measure]}",
                       f"{MEASURES[measure]} (of {res[inst]['m']})")
            rows.append((inst, version, measure, len(x), f"{r:.4f}"))
    with open(HERE / "correlations.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)

    build_pdf(res, HERE / "report.pdf")
    for inst, version, measure, points, r in rows[1:]:
        print(f"  {inst} {version:<9} {measure:<6} {points:>5}  r = {r}")
    print("wrote charts/, correlations.csv, report.pdf")


if __name__ == "__main__":
    main()
