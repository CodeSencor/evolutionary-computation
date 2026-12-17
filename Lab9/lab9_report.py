#!/usr/bin/env python3
"""Validate Lab9 results (hybrid evolutionary algorithm) and render the report (same layout as the Lab5/Lab7 reports).

Result files (written by hybrid_ea.cs), named <instance lower>S_EA_<OP1|OP2|OP2_noLS>.csv, e.g. tspaS_EA_OP1.csv:
for every run one line with its running time in µs, then ceil(n/2) lines "x;y;cost".
<instance lower>_EA_iterations.csv: "Method,Iterations,Replacements,Injections", one line per run.
For comparison the results of the previous assignments are read from ../Lab2, ../Lab5, ../Lab6 and ../Lab7, and the
best-known solution of assignment 8 from ../Lab8/<instance lower>_best_ever.csv (drawn as a dashed cycle).

Checks per run: correct number of nodes, every node exists in the instance, no repeats, and for the methods that
end with local search that no improving move is left in the neighbourhood (inter-route node exchange + two-edges
exchange), recomputed independently here.

Requires: numpy, reportlab, matplotlib (only its bundled DejaVu fonts are used).

Usage: python lab9_report.py [--results DIR] [--out FILE]
"""
import argparse
import csv
import html
from pathlib import Path

import matplotlib
import numpy as np
from reportlab.graphics.shapes import Circle, Drawing, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
                                XPreformatted)

HERE = Path(__file__).resolve().parent
INSTANCES = ["TSPA", "TSPB"]

# ---- Text you fill in (CONCLUSIONS: reportlab markup, e.g. <b>, &lt;) --------------------------------
AUTHORS = "Paweł Charkiewicz 160288, Piotr Franc 160306"
SOURCE_URL = "https://github.com/CodeSencor/evolutionary-computation"
PSEUDO_INTRO = (
    "Notation: n = number of nodes, N = ⌈n/2⌉ = number of nodes in a solution, s = the current solution "
    "(a cycle s[0], …, s[N − 1], positions modulo N), d(a, b) = Euclidean distance rounded to the nearest integer, "
    "Δ = change of the objective (Δ < 0 = improvement), P = the population of 20 distinct local optima. "
    "All three EA versions stop after the average running time of MSLS from assignment 6 (as ILS and LNS) and use "
    "one generator with seed 42 for the whole experiment. Operator 1 and operator 2 are run with local search "
    "after recombination; operator 2 is also run without it (3 methods, 20 runs each).")
PSEUDOCODE = {  # title -> (short description, pseudocode shown in <pre>)
    "Hybrid EA: steady state over an elite population of local optima": (
        "Every iteration recombines two random parents, refines the offspring with local search and inserts it "
        "only if it is better than the worst member and not a copy of any member. If nothing was replaced for more "
        "than a quarter of the time budget, a fresh random local optimum is injected (diversification).",
        """\
Input: time_limit = average running time of one MSLS run (Lab6), op ∈ {1, 2}, use_ls ∈ {yes, no}
P = empty population
while |P| < 20:
    x = LocalSearch(RandomStart())
    if x is not a copy of a member of P: add x to P
t_last = 0                                     (elapsed time of the last replacement or injection)
repeat until elapsed time ≥ time_limit
    draw two distinct parents a, b from P, every pair equally likely
    c = Recombine(a, b)                        (operator 1 or operator 2)
    if use_ls: c = LocalSearch(c)
    w = the worst member of P
    if c is not a copy of a member of P and f(c) < f(w):
        replace w with c;  t_last = elapsed time
    else if elapsed time − t_last > 0.25 · time_limit:
        x = LocalSearch(RandomStart())         (stagnation: diversification)
        if x is not a copy of a member of P: replace w with x;  t_last = elapsed time
return the best member of P"""),
    "Operator 1: common subpaths of both parents": (
        "The offspring keeps everything both parents agree on and reshuffles the rest.",
        """\
1. Common edges = pairs of nodes consecutive in both parents (every node has degree ≤ 2).
2. Connected components of the common-edge graph → subpaths:
     a cyclic component is broken at a random node, a path component is walked from an endpoint,
     an isolated common node is a single-node subpath.
3. Add single-node subpaths of random nodes not common to both parents, up to N nodes in total.
4. Connect all subpaths in random order, each traversed in a random direction → cycle with N nodes."""),
    "Operator 2: partial cycle of one parent + repair (Lab7)": (
        "The offspring inherits the order and directions of one parent, so it resembles that parent - the "
        "premature convergence risk of this operator, mitigated by the stagnation guard of the main loop.",
        """\
1. Draw the base parent at random; the other parent decides which nodes are kept.
2. Keep the nodes of the base that are also in the other parent, in the order and direction of the base
     → partial cycle of the common nodes.
3. Offspring = Repair(partial cycle)           (greedy cycle + weighted 2-regret, Lab7)"""),
    "Copies: canonical cycle key (invariant to rotation and reflection)": (
        "A cycle has no start and no direction, so one solution can be written in 2N ways. Comparing objective "
        "values instead would let different solutions collide and bias the search.",
        """\
key(cycle) = lexicographically smallest string over all N rotations of the cycle and both directions
two cycles are the same solution  ⇔  their keys are equal"""),
    "Local search: steepest with the list of improving moves (LM, Lab5)": (
        "Refines every offspring (when use_ls) and every random start.",
        """\
Neighbourhood: node exchange (inter-route) + two-edges exchange (intra-route).
LM = all improving moves sorted by Δ; take the best applicable move, apply it, evaluate only the moves that touch
the changed edges / nodes; stop when no move in LM is applicable (local optimum)."""),
    "RANDOM: random starting solution": (
        "Seeds the initial population and the injections of the stagnation guard.",
        """\
1. Shuffle all node indices (one generator with seed 42 for the whole experiment).
2. The first N of them, in that order, form the cycle."""),
}
CONCLUSIONS = (
    "All three EA variants are clearly better than the greedy heuristics, a single local search and MSLS at the "
    "same running time. ILS remains the best method on both instances (71726.05 and 48408.85 on average; the Lab6 "
    "export keeps only the last perturbation distribution - the best distribution of the Lab6 summary is slightly "
    "better, 71671.15 on TSPA and 48373.55 on TSPB).<br/><br/>"
    "Between the metaheuristics, operator 1 is the better recombination. On TSPB both EA versions with local "
    "search beat all six LNS versions on average (operator 1 48885.65, operator 2 48957.10 vs the best LNS "
    "49088.85). On TSPA the EA with operator 1 is second only to LNS with 3-5 subpaths and local search on average "
    "(71943.45 vs 71842.85), better than the other five LNS versions, and its best run (71560) is better than the "
    "best run of any LNS version (71698). Operator 2 is clearly worse on TSPA (72504.35, behind every LNS version "
    "except random nodes without LS): its offspring keep the order and the traversal directions of one parent, "
    "which limits the diversity of the population.<br/><br/>"
    "The population dynamics show the same picture. Operator 1 replaces the worst member in about half of the "
    "iterations (on average 144.6 of 292.7 on TSPA, 114.1 of 259.4 on TSPB) and the stagnation guard never fires. "
    "Operator 2 runs more iterations (513.4 and 391.6 on average; its offspring are close to a parent, so the "
    "local search is cheap), but only 10-15% of them replace a member (51.6 and 59.5 on average) and the guard "
    "fires in many runs (0.80 and 0.45 injections per run on average, up to 2) - the signature of the premature "
    "convergence this operator is exposed to. Without local search operator 2 runs 2.2-2.4× more iterations "
    "(1142.1 and 955.3 on average, up to 2355) but ends worse (72809.50 vs 72504.35 on TSPA, 49335.90 vs 48957.10 "
    "on TSPB): the local search after recombination is worth its cost.<br/><br/>"
    "Note that the EA times were measured on a different machine than the Lab6-Lab7 results, so the number of "
    "iterations is only approximately comparable.")
# --------------------------------------------------------------------------------------------------

LNS_IT = "../Lab7/{lower}_LNS_iterations.csv"
EA_IT = "{lower}_EA_iterations.csv"
METHODS = [  # (file relative to --results, label, runs, local optimum expected, iterations file, key in it)
    ("../Lab2/{inst}_greedy_cycle_weighted.csv", "Greedy cycle + weighted 2-regret (Lab2)", 200, False, None, None),
    ("../Lab2/{inst}_NNAP_weighted.csv", "Nearest neighbour (any position) + weighted 2-regret (Lab2)", 200, False,
     None, None),
    ("../Lab5/{lower}S_ES_R_LM.csv", "Steepest LS with LM, random start (Lab5)", 200, True, None, None),
    ("../Lab6/{lower}S_MSLS.csv", "MSLS, 400 local searches per run (Lab6)", 20, True, None, None),
    ("../Lab6/{lower}S_ILS.csv", "ILS (Lab6, perturbation sizes 8 × 11, then 20)", 20, True, None, None),
    ("../Lab7/{lower}S_LNS_RN_LS.csv", "LNS, random nodes, with LS (Lab7)", 20, True, LNS_IT, "LNS_RN_LS"),
    ("../Lab7/{lower}S_LNS_RN_noLS.csv", "LNS, random nodes, without LS (Lab7)", 20, False, LNS_IT, "LNS_RN_noLS"),
    ("../Lab7/{lower}S_LNS_SP_LS.csv", "LNS, single subpath, with LS (Lab7)", 20, True, LNS_IT, "LNS_SP_LS"),
    ("../Lab7/{lower}S_LNS_SP_noLS.csv", "LNS, single subpath, without LS (Lab7)", 20, False, LNS_IT, "LNS_SP_noLS"),
    ("../Lab7/{lower}S_LNS_MP_LS.csv", "LNS, 3-5 subpaths, with LS (Lab7)", 20, True, LNS_IT, "LNS_MP_LS"),
    ("../Lab7/{lower}S_LNS_MP_noLS.csv", "LNS, 3-5 subpaths, without LS (Lab7)", 20, False, LNS_IT, "LNS_MP_noLS"),
    ("{lower}S_EA_OP1.csv", "Hybrid EA, operator 1, with LS", 20, True, EA_IT, "EA_OP1"),
    ("{lower}S_EA_OP2.csv", "Hybrid EA, operator 2, with LS", 20, True, EA_IT, "EA_OP2"),
    ("{lower}S_EA_OP2_noLS.csv", "Hybrid EA, operator 2, without LS", 20, False, EA_IT, "EA_OP2_noLS"),
]


def read_rows(path):
    """Node lines -> (x, y, cost) ints; a single-value line is a run time (decimal comma accepted).
    Comment lines (#..., in the Lab2/Lab5 files) are skipped."""
    rows = [line.split(";") for line in path.read_text().split() if line.strip() and not line.startswith("#")]
    return [(float(r[0].replace(",", ".")),) if len(r) == 1 else tuple(int(v) for v in r) for r in rows]


def load_instance(path):
    nodes = np.array(read_rows(path), dtype=np.int64)
    d = np.hypot(*(nodes[:, None, :2] - nodes[None, :, :2]).transpose(2, 0, 1))
    return nodes, np.round(d).astype(np.int64), nodes[:, 2]


def split_runs(rows, size):
    """Returns ([node rows per run], [time per run] or None)."""
    if not any(len(r) == 1 for r in rows):
        return [rows[i:i + size] for i in range(0, len(rows), size)], None
    runs, times = [], []
    for r in rows:
        if len(r) == 1:
            runs.append([])
            times.append(float(r[0]))
        elif runs:
            runs[-1].append(r)
    return runs, times


def load_runs(path, nodes, expected_runs):
    """Returns (list of index arrays, or None for an invalid run; times or None; list of error messages)."""
    lookup = {tuple(r): i for i, r in enumerate(nodes.tolist())}
    size = (len(nodes) + 1) // 2
    chunks, times = split_runs(read_rows(path), size)
    errors, runs = [], []
    for run_no, chunk in enumerate(chunks):
        idx = [lookup.get(row[:3]) for row in chunk]
        if len(chunk) != size:
            errors.append(f"run #{run_no}: {len(chunk)} nodes, expected {size}")
        elif None in idx:
            errors.append(f"run #{run_no}: node {chunk[idx.index(None)]} is not in the instance")
        elif len(set(idx)) != size:
            errors.append(f"run #{run_no}: repeated nodes")
        else:
            runs.append(np.array(idx))
            continue
        runs.append(None)
    if len(runs) != expected_runs:
        errors.append(f"{len(runs)} runs, expected {expected_runs}")
    return runs, times, errors


def load_iterations(path):
    """Method -> {column: [value per run]} (Iterations; Replacements / Injections for the EA)."""
    if not path.exists():
        return {}
    out = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            d = out.setdefault(r["Method"], {})
            for col, v in r.items():
                if col != "Method" and v:
                    d.setdefault(col, []).append(int(v))
    return out


def load_best_known(path):
    """Lab8 best-known solution 'Objective;Nodes' (space separated node indices) -> (objective, array) or None."""
    if not path.exists():
        return None
    for line in path.read_text().splitlines()[1:]:
        if ";" in line:
            obj, nodes = line.split(";", 1)
            return int(obj), np.array([int(v) for v in nodes.split()])
    return None


def objective(t, D, c):
    return int(D[t, np.roll(t, -1)].sum() + c[t].sum())


def best_delta(t, D, c):
    """Smallest objective change over inter-route exchange + two-edges exchange (>= 0 means local optimum)."""
    prv, nxt = np.roll(t, 1), np.roll(t, -1)
    unused = np.setdiff1d(np.arange(len(c)), t)
    inter = (D[prv[:, None], unused] + D[unused[None, :], nxt[:, None]] + c[unused][None, :]
             - (D[prv, t] + D[t, nxt] + c[t])[:, None])
    # two-edges exchange: remove (t_i,t_i+1),(t_j,t_j+1), add (t_i,t_j),(t_i+1,t_j+1); adjacent pairs give 0
    edge = D[t, nxt]
    intra_d = (D[t[:, None], t] + D[nxt[:, None], nxt] - edge[:, None] - edge[None, :])[
        np.triu_indices(len(t), 1)]  # i < j only: the diagonal would be a bogus negative
    return int(min(inter.min(), intra_d.min()))


def self_test():
    rng = np.random.default_rng(0)
    nodes = np.column_stack([rng.integers(0, 100, (12, 2)), rng.integers(0, 50, 12)])
    D = np.round(np.hypot(*(nodes[:, None, :2] - nodes[None, :, :2]).transpose(2, 0, 1))).astype(np.int64)
    c, t = nodes[:, 2], rng.permutation(12)[:6]
    base = objective(t, D, c)
    inter = [objective(np.where(t == a, u, t), D, c) - base for a in t for u in set(range(12)) - set(t)]
    opt2 = [objective(np.r_[t[:i + 1], t[i + 1:j + 1][::-1], t[j + 1:]], D, c) - base
            for i in range(6) for j in range(i + 1, 6)]
    assert best_delta(t, D, c) == min(inter + opt2)
    runs, times = split_runs([(5,), (1, 2, 3), (4, 5, 6), (7,), (1, 2, 3), (4, 5, 6)], 2)
    assert times == [5, 7] and len(runs) == 2 and runs[1] == [(1, 2, 3), (4, 5, 6)]


def stats(values):
    return (float(np.mean(values)), min(values), max(values)) if values else None


def evaluate(path, nodes, D, c, expected_runs, check_local_opt, dyn):
    dyn = dyn or {}
    res = {"file": path.name, "exists": path.exists(), "check_local_opt": check_local_opt,
           "iters": stats(dyn.get("Iterations")), "repl": stats(dyn.get("Replacements")),
           "inj": stats(dyn.get("Injections"))}
    if not path.exists():
        res["errors"] = [f"missing file {path}"]
        return res
    runs, times, errors = load_runs(path, nodes, expected_runs)
    objs = [objective(t, D, c) if t is not None else None for t in runs]
    valid = [o for o in objs if o is not None]
    res.update(runs=runs, objs=objs, errors=errors, n_runs=len(runs), n_valid=len(valid),
               obj=stats(valid), time=stats([t / 1000 for t in times] if times else times))  # µs in the CSV -> ms
    if valid:
        res["best"] = min((o, i) for i, o in enumerate(objs) if o is not None)
    deltas = [best_delta(t, D, c) for t in runs if t is not None]
    res["local_opt"] = sum(d >= 0 for d in deltas)
    res["worst_delta"] = min(deltas) if deltas else None
    return res


# ---- PDF ------------------------------------------------------------------------------------------
# DejaVu (shipped with matplotlib) has ł, Δ, ⌈ ⌉, →, ≥, which the built-in PDF fonts lack.
_FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for _name, _file in (("DejaVu", "DejaVuSans.ttf"), ("DejaVu-Bold", "DejaVuSans-Bold.ttf"),
                     ("DejaVuMono", "DejaVuSansMono.ttf")):
    pdfmetrics.registerFont(TTFont(_name, str(_FONTS / _file)))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu", boldItalic="DejaVu-Bold")

MARGIN = 2 * cm
FRAME_W = A4[0] - 2 * MARGIN
OK, BAD, INFO = "#1a7f37", "#b42318", "#666666"
_ss = getSampleStyleSheet()


def _style(name, parent, **kw):
    kw.setdefault("fontName", "DejaVu")
    return ParagraphStyle(name, parent=_ss[parent], **kw)


H1 = _style("h1", "Heading1", fontName="DejaVu-Bold")
H2 = _style("h2", "Heading2", fontName="DejaVu-Bold")
H3 = _style("h3", "Heading3", fontName="DejaVu-Bold", fontSize=11)
H4 = _style("h4", "Heading4", fontName="DejaVu-Bold", fontSize=9)
BODY = _style("body", "BodyText", fontSize=9.5, leading=13)
CELL = _style("cell", "BodyText", fontSize=8.5, leading=10.5, alignment=TA_RIGHT)
CELL_L = _style("cell_l", "BodyText", fontSize=8.5, leading=10.5)
CELL_C = _style("cell_c", "BodyText", fontSize=8.5, leading=10.5, alignment=TA_CENTER)
SMALL = _style("small", "BodyText", fontSize=8, leading=10, spaceBefore=0, spaceAfter=1)
MONO = _style("mono", "Code", fontName="DejaVuMono", fontSize=7.5, leading=9.5, leftIndent=0,
              backColor=colors.HexColor("#f6f6f6"), borderPadding=4, spaceBefore=4, spaceAfter=8)
esc = html.escape


def _table(data, first_col_w):
    rest = (FRAME_W - first_col_w) / (len(data[0]) - 1)
    t = Table(data, colWidths=[first_col_w] + [rest] * (len(data[0]) - 1), repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f2f2f2")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    return t


def results_table(rows, key, digits, best_of=min):
    """rows: [(label, {instance: res})]; per instance columns Min / Avg / Max; the best value in each column in bold
    (best_of=None: nothing in bold)."""
    stats_order = (("Min", 1), ("Avg", 0), ("Max", 2))  # (header, index in the (av, lo, hi) tuple)
    cols = [(i, k) for i in INSTANCES for _, k in stats_order]
    best = {c: best_of((r[c[0]][key][c[1]] for _, r in rows if r[c[0]].get(key)), default=None) if best_of else None
            for c in cols}
    data = [[Paragraph("<b>Method</b>", CELL_L)] + [x for i in INSTANCES for x in
                                                   (Paragraph(f"<b>{i}</b>", CELL_C), "", "")],
            [""] + [Paragraph(f"<b>{h}</b>", CELL) for _ in INSTANCES for h, _ in stats_order]]
    for label, r in rows:
        line = [Paragraph(esc(label), CELL_L)]
        for i, k in cols:
            v = r[i][key][k] if r[i].get(key) else None
            txt = "n/a" if v is None else f"{v:.{0 if isinstance(v, (int, np.integer)) else digits}f}"
            line.append(Paragraph(f"<b>{txt}</b>" if v is not None and v == best[(i, k)] else txt, CELL))
        data.append(line)
    t = _table(data, 130)
    t.setStyle(TableStyle([("SPAN", (0, 0), (0, 1)), ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#f2f2f2"))] +
                          [("SPAN", (1 + 3 * n, 0), (3 + 3 * n, 0)) for n in range(len(INSTANCES))]))
    return t


def _colored(txt, ok, color=None):
    return Paragraph(f'<font color="{color or (OK if ok else BAD)}"><b>{esc(txt)}</b></font>', CELL)


def validation_table(rows):
    data = [[Paragraph("<b>Method</b>", CELL_L)] + [
        Paragraph(f"<b>{i} {what}</b>", CELL) for i in INSTANCES for what in ("valid", "local optima")]]
    for label, r in rows:
        line = [Paragraph(esc(label), CELL_L)]
        for inst in INSTANCES:
            res = r[inst]
            if not res["exists"]:
                line += [_colored("missing", False), Paragraph("", CELL)]
                continue
            ok = res["n_valid"] == res["n_runs"] and not res["errors"]
            line.append(_colored(f'{res["n_valid"]} / {res["n_runs"]}', ok))
            if res["n_valid"]:
                lo_ok = res["local_opt"] == res["n_valid"]
                extra = "" if lo_ok else f' (best Δ {res["worst_delta"]})'
                # methods without a final local search are not expected to end in a local optimum: grey, not red
                line.append(_colored(f'{res["local_opt"]} / {res["n_valid"]}{extra}', lo_ok,
                                     None if res["check_local_opt"] else INFO))
            else:
                line.append(Paragraph("–", CELL))
        data.append(line)
    return _table(data, 170)


def plot_drawing(t, nodes, best_known=None, W=440):
    x, y, cost = nodes[:, 0], nodes[:, 1], nodes[:, 2]
    pad, legend_h = 10, 18
    H = min(W * 0.75, (W - 2 * pad) * max(np.ptp(y), 1) / max(np.ptp(x), 1) + 2 * pad)  # follow the data's aspect
    k = W / 640  # marker sizes as in the 640-wide HTML plots
    s = min((W - 2 * pad) / max(np.ptp(x), 1), (H - 2 * pad) / max(np.ptp(y), 1))
    px = lambda i: (pad + (x[i] - x.min()) * s, legend_h + pad + (y[i] - y.min()) * s)
    f = (cost - cost.min()) / max(np.ptp(cost), 1)
    shade = lambda v: colors.Color((255 - 120 * v) / 255, (220 - 220 * v) / 255, (60 - 60 * v) / 255)
    d = Drawing(W, H + legend_h)
    d.add(Rect(0, legend_h, W, H, fillColor=colors.white, strokeColor=colors.HexColor("#dddddd"), strokeWidth=0.5))
    if best_known is not None:  # Lab8 best-known cycle under the solution, dashed
        d.add(Polygon([v for i in best_known[1] for v in px(i)], fillColor=None, strokeDashArray=[3, 2],
                      strokeColor=colors.HexColor("#999999"), strokeWidth=1.0 * k))
    d.add(Polygon([v for i in t for v in px(i)], fillColor=None,
                  strokeColor=colors.HexColor("#3b6ea5"), strokeWidth=1.4 * k))
    used = set(t.tolist())
    for i in range(len(nodes)):
        cx, cy = px(i)
        r = (3 + 6 * f[i]) * k
        if i in used:
            d.add(Circle(cx, cy, r, fillColor=shade(f[i]), strokeColor=colors.HexColor("#222222"), strokeWidth=0.6 * k))
        else:
            d.add(Circle(cx, cy, r, fillColor=None, strokeColor=colors.HexColor("#aaaaaa"), strokeWidth=0.8 * k))
    cx, cy = px(t[0])
    d.add(Circle(cx, cy, (6 + 6 * f[t[0]]) * k, fillColor=None, strokeColor=colors.HexColor("#222222"),
                 strokeWidth=1.2 * k))
    for j in range(30):  # gradient bar of the legend
        d.add(Rect(j * 3, 4, 3, 8, fillColor=shade(j / 29), strokeColor=None))
    bk = f" · dashed = best known ({best_known[0]})" if best_known is not None else ""
    d.add(String(96, 5, f"node cost {cost.min()} → {cost.max()} (colour and size) · hollow grey = not selected "
                        f"· ring = first node{bk}", fontName="DejaVu", fontSize=6.5,
                 fillColor=colors.HexColor("#555555")))
    return d


def instance_section(inst, nodes, rows, best_known):
    out = [PageBreak(), Paragraph(f"Instance {inst}", H2)]
    for label, r in rows:
        res = r[inst]
        if "best" not in res:
            out += [Paragraph(esc(label), H3), Paragraph(f'<font color="{BAD}"><b>No valid runs.</b></font>', BODY)]
            continue
        obj, run = res["best"]
        t = res["runs"][run]
        out.append(KeepTogether([
            Paragraph(esc(label), H3),
            Paragraph(f"Best of {res['n_valid']} valid runs: run #{run} with objective <b>{obj}</b>.", BODY),
            plot_drawing(t, nodes, best_known),
            Paragraph("Best solution (node indices, from 0)", H4),
            Paragraph(", ".join(map(str, t)), _style(f"nodes{inst}{run}{label}", "BodyText", fontName="DejaVuMono",
                                                       fontSize=7, leading=9)),
        ]))
    return out


def _page_number(canvas, doc):
    canvas.setFont("DejaVu", 8)
    canvas.drawRightString(A4[0] - MARGIN, 1.2 * cm, str(doc.page))


def build_pdf(out, rows, data, best_known, problems):
    longest = max(len(line) for _, v in PSEUDOCODE.values() for line in v.splitlines())
    mono = ParagraphStyle("mono_fit", parent=MONO, fontSize=min(8.0, FRAME_W / (0.602 * longest)))
    mono.leading = mono.fontSize * 1.3
    it_rows = [(label, r) for (_, label, _, _, _, it_key), (_, r) in zip(METHODS, rows) if it_key]
    ea_rows = [(label, r) for (_, label, _, _, it_file, _), (_, r) in zip(METHODS, rows) if it_file == EA_IT]
    story = [Paragraph("Hybrid evolutionary algorithm", H1), Paragraph(esc(AUTHORS), H2),
             Paragraph("Objective = cycle length (Euclidean, rounded to nearest integer) + sum of selected node "
                       "costs. Lower is better.", BODY),
             Paragraph("Pseudocode", H2), Paragraph(esc(PSEUDO_INTRO), BODY)]
    for k, (desc, code) in PSEUDOCODE.items():
        story += [KeepTogether([Paragraph(esc(k), H3), Paragraph(esc(desc), BODY), XPreformatted(esc(code), mono)])]
    story += [PageBreak(), Paragraph("Computational experiment", H2),
              Paragraph(f"Instances: {', '.join(INSTANCES)}. Three hybrid EA versions (two recombination operators; "
                        "operator 2 also without local search after recombination), each run 20 times with the time "
                        "limit equal to the average running time of MSLS from assignment 6. For comparison: the best "
                        "greedy heuristics (Lab2, 200 runs, one per starting node), the best steepest local search "
                        "(Lab5, 200 runs), MSLS and ILS (Lab6, 20 runs) and the six LNS versions (Lab7, 20 runs). "
                        "For each instance: minimum, average and maximum over the valid runs; in each column the "
                        "best value is in bold.", BODY),
              Paragraph("Objective function", H3), results_table(rows, "obj", 2),
              Paragraph("Running time [ms]", H3),
              Paragraph("Time of one run (n/a: the greedy result files store no times).", BODY),
              results_table(rows, "time", 2),
              Paragraph("Number of iterations of the main loop", H3),
              Paragraph("LNS: destroy-repair(-local search) iterations of one run; EA: recombination iterations of "
                        "one run (the local search of the initial solution / population is not counted). The "
                        "highest value in each column is in bold.", BODY),
              results_table(it_rows, "iters", 1, best_of=max),
              KeepTogether([
                  Paragraph("Population dynamics of the EA", H3),
                  Paragraph("Replacements = offspring that replaced the worst population member; injections = fresh "
                            "random local optima inserted by the stagnation guard (no replacement for more than 25% "
                            "of the time budget). Per run.", BODY),
                  results_table(ea_rows, "repl", 1, best_of=None), Spacer(1, 6),
                  results_table(ea_rows, "inj", 2, best_of=None)]),
              KeepTogether([
                  Paragraph("Validation", H3),
                  Paragraph("Valid = the run has ⌈n/2⌉ distinct nodes of the instance. Local optima = no improving "
                            "move remains in the neighbourhood of the local search (checked independently by the "
                            "report script; \"best Δ\" is the most improving move left). Grey = the method does not "
                            "end with local search, so a local optimum is not expected.", BODY),
                  validation_table(rows)]), Spacer(1, 6)]
    story += ([Paragraph(f'<font color="{BAD}">• {esc(p)}</font>', SMALL) for p in problems] if problems else
              [Paragraph(f'<font color="{OK}"><b>All runs valid and all runs of the methods ending with local search '
                         'are local optima.</b></font>', BODY)])
    for inst in INSTANCES:
        story += instance_section(inst, data[inst][0], ea_rows, best_known[inst])
    story += [Spacer(1, 12), Paragraph(f'Source code: <a href="{SOURCE_URL}" color="blue">{SOURCE_URL}</a>', BODY),
              Paragraph("Conclusions", H2), Paragraph(CONCLUSIONS, BODY)]
    SimpleDocTemplate(str(out), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN,
                      bottomMargin=MARGIN, title="TSP hybrid evolutionary algorithm", author=AUTHORS
                      ).build(story, onFirstPage=_page_number, onLaterPages=_page_number)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=HERE,
                    help="folder with the Lab9 result CSVs and TSPA.csv/TSPB.csv (default: this folder)")
    ap.add_argument("--out", type=Path, default=HERE / "lab9_report.pdf")
    a = ap.parse_args()
    self_test()

    rows = [(label, {}) for _, label, _, _, _, _ in METHODS]
    data, best_known = {}, {}
    for inst in INSTANCES:
        fmt = dict(inst=inst, lower=inst.lower())
        inst_file = a.results / f"{inst}.csv"
        if not inst_file.exists():
            raise SystemExit(f"{inst_file} not found")
        nodes, D, c = data[inst] = load_instance(inst_file)
        best_known[inst] = load_best_known(a.results / "../Lab8/{lower}_best_ever.csv".format(**fmt))
        iterations = {}
        for (file, label, runs, local_opt, it_file, it_key), (_, r) in zip(METHODS, rows):
            print(f"checking {inst} {label} ...", flush=True)
            if it_file and it_file not in iterations:
                iterations[it_file] = load_iterations(a.results / it_file.format(**fmt))
            dyn = iterations[it_file].get(it_key) if it_file else None
            r[inst] = evaluate(a.results / file.format(**fmt), nodes, D, c, runs, local_opt, dyn)

    problems = [f"{inst} / {label}: {e}" for label, r in rows for inst in INSTANCES
                for e in r[inst]["errors"][:3] + ([f"… {len(r[inst]['errors']) - 3} more errors"]
                                                   if len(r[inst]["errors"]) > 3 else [])]
    problems += [f"{inst} / {label}: {r[inst]['n_valid'] - r[inst]['local_opt']} runs are not local optima "
                 f"(best remaining Δ = {r[inst]['worst_delta']})"
                 for label, r in rows for inst in INSTANCES
                 if r[inst]["check_local_opt"] and r[inst].get("n_valid")
                 and r[inst]["local_opt"] != r[inst]["n_valid"]]

    build_pdf(a.out, rows, data, best_known, problems)
    print(f"\nwrote {a.out}")
    print("\n".join(problems) if problems else "all checks passed")


if __name__ == "__main__":
    main()
