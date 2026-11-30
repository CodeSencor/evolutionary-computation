"""Builds an HTML report (stats, best-solution plot, index list, conclusions) from results files.

Usage:
    python visualize.py      # all eight methods on TSPA and TSPB (see DEFAULT_RUNS)
    python visualize.py --run INSTANCE RESULTS METHOD [--run ...] [--source FILE] [-o report.html]

Instance file: x;y;cost per line. Results file: consecutive runs of ceil(N/2) lines, each x;y;cost.
Objective: closed cycle length (Euclidean distances rounded to nearest int) + sum of node costs.
Only runs that pass the (internal) solution check count towards the statistics and the best solution.
"""
import argparse
import html
import math
import os
import shutil
import statistics
import subprocess
import tempfile

# (method name, results file stem)
METHOD_FILES = [
    ("Random", "random"),
    ("Nearest neighbor (end)", "NNEPs"),
    ("Nearest neighbor (any position)", "NNAPs"),
    ("Greedy cycle", "greedy_cycles"),
    ("Nearest neighbor (any position) + 2-regret", "NNAP_regrets"),
    ("Greedy cycle + 2-regret", "greedy_cycle_regrets"),
    ("Nearest neighbor (any position) + weighted sum", "NNAP_weighted"),
    ("Greedy cycle + weighted sum", "greedy_cycle_weighted"),
]

# Results file prefix per instance, e.g. TSPA -> TSPA_random.csv, TSPB -> TSPB_random.csv.
INSTANCES = [("TSPA", "TSPA_"), ("TSPB", "TSPB_")]

DEFAULT_RUNS = [
    (f"{inst}.csv", f"{prefix}{stem}.csv", method)
    for inst, prefix in INSTANCES
    for method, stem in METHOD_FILES
]

BASE_METHODS = ["Nearest neighbor (any position)", "Greedy cycle"]

PSEUDOCODE_NOTE = (
    "All methods read the instance into masterArray, which stores every node (x, y, cost). "
    "M = number of runs (one per row; for the heuristics, row m starts from node m), "
    "N = solution size = \u2308n/2\u2309, d(a, b) = Euclidean distance rounded to the nearest integer. "
    "For the regret-based methods, best1(k) and best2(k) are the smallest and the second smallest "
    "insertion cost of node k over all allowed positions, and regret(k) = best2(k) \u2212 best1(k) "
    "(0 when only one position exists)."
)

PSEUDOCODE = {
    "Nearest neighbor (any position) + 2-regret": """\
0. Compute an n \u00d7 n distance matrix d between every pair of nodes.
1. Initialise M lists of length N.
2. For every row m:
3.     Put node m at position 0.
4.     While row m holds fewer than N nodes:
5.         For every unused node k, compute the insertion cost at every position on the open path:
               before the first node:          d(k, first) + cost(k)
               between neighbours a and b:     d(a, k) + d(k, b) \u2212 d(a, b) + cost(k)
               after the last node:            d(last, k) + cost(k)
           Take the smallest value best1(k), the second smallest best2(k), and the position pos(k)
           that gives best1(k). regret(k) = best2(k) \u2212 best1(k).
6.         Choose the node k with the greatest regret (ties: smaller best1) and insert it at pos(k).
           Mark it as used.
7. Repeat until every list holds N nodes.""",
    "Greedy cycle + 2-regret": """\
0. Compute an n \u00d7 n distance matrix d between every pair of nodes.
1. Initialise M lists of length N.
2. For every row m:
3.     Put node m at position 0.
4.     While row m holds fewer than N nodes:
5.         For every unused node k, compute the insertion cost for every edge (a, b) of the
           cycle, including the closing edge:
               d(a, k) + d(k, b) \u2212 d(a, b) + cost(k)
           Take the smallest value best1(k), the second smallest best2(k), and the edge pos(k)
           that gives best1(k). regret(k) = best2(k) \u2212 best1(k).
6.         Choose the node k with the greatest regret (ties: smaller best1) and insert it into
           the edge pos(k). Mark it as used.
7. Repeat until every list holds N nodes.""",
    "Nearest neighbor (any position) + weighted sum": """\
0. Compute an n \u00d7 n distance matrix d between every pair of nodes.
1. Initialise M lists of length N.
2. For every row m:
3.     Put node m at position 0.
4.     While row m holds fewer than N nodes:
5.         For every unused node k, compute best1(k), best2(k), regret(k) and pos(k) exactly as in
           the 2-regret variant, over all positions on the open path (start, between, end).
6.         Compute the weighted criterion:
               score(k) = w1 \u00b7 regret(k) \u2212 w2 \u00b7 best1(k),    w1 = w2 = 1
           (the regret is rewarded, the immediate cost of the best insertion is penalised).
7.         Choose the node k with the greatest score and insert it at pos(k). Mark it as used.
8. Repeat until every list holds N nodes.""",
    "Greedy cycle + weighted sum": """\
0. Compute an n \u00d7 n distance matrix d between every pair of nodes.
1. Initialise M lists of length N.
2. For every row m:
3.     Put node m at position 0.
4.     While row m holds fewer than N nodes:
5.         For every unused node k, compute best1(k), best2(k), regret(k) and pos(k) exactly as in
           the 2-regret variant, over every edge of the cycle (including the closing edge).
6.         Compute the weighted criterion:
               score(k) = w1 \u00b7 regret(k) \u2212 w2 \u00b7 best1(k),    w1 = w2 = 1
           (the regret is rewarded, the immediate cost of the best insertion is penalised).
7.         Choose the node k with the greatest score and insert it into the edge pos(k).
           Mark it as used.
8. Repeat until every list holds N nodes.""",
}


def pct(value, base):
    return (value - base) / base * 100


# Weights of the weighted sum, score(k) = W1 * regret(k) - W2 * best1(k), used for the comparison.
WEIGHTS = (1, 1)

# Weight exploration: instance -> base method -> [(w1:w2, min, avg, max), ...] over all starting nodes.
_NN, _GC = "Nearest neighbor (any position)", "Greedy cycle"
WEIGHT_RESULTS = {
    "TSPA": {
        _NN: [("1:0.5", 73614, 76408.1, 79873), ("1:0.67", 72432, 76154.3, 79055), ("1:1", 72419, 75549.4, 78504),
              ("1:1.5", 72306, 74872.2, 77634), ("1:2", 72134, 75279.7, 78210)],
        _GC: [("1:0.5", 72575, 74277.2, 76095), ("1:0.67", 72103, 73818.0, 75451), ("1:1", 72011, 73353.5, 75532),
              ("1:1.5", 72144, 73273.7, 75260), ("1:2", 72049, 73189.0, 75274)],
    },
    "TSPB": {
        _NN: [("1:0.5", 51286, 54710.1, 60794), ("1:0.67", 49995, 54108.7, 60833), ("1:1", 50485, 55698.9, 61406),
              ("1:1.5", 51784, 53690.8, 59611), ("1:2", 52302, 56150.8, 63489)],
        _GC: [("1:0.5", 52788, 59659.1, 63809), ("1:0.67", 51637, 57696.2, 63218), ("1:1", 52731, 57863.3, 63370),
              ("1:1.5", 52197, 55548.3, 61238), ("1:2", 52099, 55714.3, 62556)],
    },
}

WEIGHT_TEXT = [
    "In the weighted sum, the node with the greatest score(k) = w1 \u00b7 regret(k) \u2212 w2 \u00b7 best1(k) is "
    "inserted. The ratio w1 : w2 sets the trade-off between the regret (how much the node loses by waiting) and the "
    "immediate cost of its best insertion; w2 = 0 gives pure 2-regret.",
    "We tested five ratios (1:0.5, 1:0.67, 1:1, 1:1.5 and 1:2) for both base methods on both instances. Every setting "
    "was run from each of the 200 starting nodes; the tables show the minimum, average and maximum objective "
    "(the lowest average of each method is in bold).",
    "Giving too little weight to the insertion cost (1:0.5) is usually the worst choice, which confirms that the "
    "regret alone is not enough. The best results lie between 1:1 and 1:2. The lowest average is reached for 1:1.5 in "
    "three of the four cases, and in the remaining one (Greedy cycle on TSPA) 1:2 is only 0.1% better. The ratio "
    "matters most on TSPB, where 1:1.5 improves the average by 3.6\u20134.0% over 1:1, while on TSPA the differences "
    "between 1:1 and 1:2 stay below 1%. The best minimum falls on a different ratio in every case, so the averages "
    "are the more reliable basis for choosing the weights.",
]


def weights_label():
    w1, w2 = WEIGHTS
    return f"w1 = w2 = {w1}" if w1 == w2 else f"w1 = {w1}, w2 = {w2}"


def weights_section():
    e = html.escape
    parts = ["<h2>Exploration of weights</h2>"] + [f"<p>{e(t)}</p>" for t in WEIGHT_TEXT]
    parts.append(f"<p>For the comparison below, one common ratio ({WEIGHTS[0]} : {WEIGHTS[1]}) is used for all "
                 f"instances and both base methods.</p>")
    for inst, methods in WEIGHT_RESULTS.items():
        names = list(methods)
        best_avg = {m: min(r[2] for r in methods[m]) for m in names}
        head1 = ('<tr><th rowspan="2">Weights (w1 : w2)</th>'
                 + "".join(f'<th colspan="3">{e(m)}</th>' for m in names) + "</tr>")
        head2 = "<tr>" + "<th>Min</th><th>Average</th><th>Max</th>" * len(names) + "</tr>"
        rows = []
        for i in range(len(methods[names[0]])):
            cells = f"<td>{e(methods[names[0]][i][0].replace(':', ' : '))}</td>"
            for m in names:
                _, mn, avg, mx = methods[m][i]
                avg_s = f"{avg:.1f}"
                if avg == best_avg[m]:
                    avg_s = f"<b>{avg_s}</b>"
                cells += f"<td>{mn}</td><td>{avg_s}</td><td>{mx}</td>"
            rows.append(f"<tr>{cells}</tr>")
        parts.append(f"<h3>{e(inst)}</h3><table>{head1}{head2}{''.join(rows)}</table>")
    return "".join(parts)


def read_rows(path):
    with open(path) as f:
        return [tuple(int(v) for v in line.strip().split(";")) for line in f if line.strip()]


def objective(tour, nodes):
    dist = sum(round(math.dist(nodes[a][:2], nodes[b][:2])) for a, b in zip(tour, tour[1:] + tour[:1]))
    return dist + sum(nodes[i][2] for i in tour)


def check(tour, nodes, size):
    problems = []
    if len(tour) != size:
        problems.append(f"expected {size} nodes, got {len(tour)}")
    if len(set(tour)) != len(tour):
        problems.append(f"{len(tour) - len(set(tour))} duplicate node(s)")
    if any(not 0 <= i < len(nodes) for i in tour):
        problems.append("index out of range")
    return problems


def load_runs(instance_path, results_path):
    nodes = read_rows(instance_path)
    index_of = {}
    for i, n in enumerate(nodes):
        if n in index_of:
            raise ValueError(f"{instance_path}: nodes {index_of[n]} and {i} are identical, cannot map results to indices")
        index_of[n] = i
    size = math.ceil(len(nodes) / 2)
    rows = read_rows(results_path)
    if not rows:
        raise ValueError(f"{results_path} is empty")
    if len(rows) % size:
        raise ValueError(f"{results_path}: {len(rows)} rows is not a multiple of solution size {size}")
    unknown = [r for r in rows if r not in index_of]
    if unknown:
        raise ValueError(f"{results_path}: {len(unknown)} row(s) not found in {instance_path}, e.g. {unknown[0]}")
    tours = [[index_of[r] for r in rows[k:k + size]] for k in range(0, len(rows), size)]
    return nodes, tours, size


def cost_color(t):
    r = round(255 - 120 * t)
    g = round(220 * (1 - t))
    b = round(60 * (1 - t))
    return f"rgb({r},{g},{b})"


def svg_plot(nodes, tour, width=640, height=480, pad=20):
    xs, ys, cs = zip(*nodes)
    sx = (width - 2 * pad) / ((max(xs) - min(xs)) or 1)
    sy = (height - 2 * pad) / ((max(ys) - min(ys)) or 1)
    s = min(sx, sy)
    px = lambda x: pad + (x - min(xs)) * s
    py = lambda y: height - pad - (y - min(ys)) * s
    cmin, cmax = min(cs), max(cs)
    norm = lambda c: (c - cmin) / ((cmax - cmin) or 1)

    chosen = set(tour)
    pts = " ".join(f"{px(nodes[i][0]):.1f},{py(nodes[i][1]):.1f}" for i in tour)
    out = [f'<svg viewBox="0 0 {width} {height}" class="plot" role="img" aria-label="Best solution plot">',
           f'<polygon points="{pts}" fill="none" stroke="#3b6ea5" stroke-width="1.4"/>']
    for i, (x, y, c) in enumerate(nodes):
        t = norm(c)
        r = 3 + 6 * t
        if i in chosen:
            out.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="{r:.1f}" fill="{cost_color(t)}" '
                       f'stroke="#222" stroke-width="0.6"><title>node {i}: ({x}, {y}) cost {c}</title></circle>')
        else:
            out.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="{r:.1f}" fill="none" stroke="#aaa" '
                       f'stroke-width="0.8"><title>node {i} (unused): ({x}, {y}) cost {c}</title></circle>')
    start = nodes[tour[0]]
    out.append(f'<circle cx="{px(start[0]):.1f}" cy="{py(start[1]):.1f}" r="11" fill="none" stroke="#3b6ea5" '
               f'stroke-width="2"><title>start: node {tour[0]}</title></circle></svg>')
    legend = (f'<div class="legend"><span class="bar"></span> node cost {cmin} &rarr; {cmax} '
              f'(colour and size) &middot; hollow grey = not selected &middot; ring = first node</div>')
    return "\n".join(out) + legend


def build_report(runs, source):
    e = html.escape
    pseudo = "".join(f"<h3>{e(m)}</h3><pre>{e(PSEUDOCODE[m])}</pre>"
                     for m in dict.fromkeys(method for _, _, method in runs) if m in PSEUDOCODE)
    if pseudo:
        pseudo = pseudo.replace("w1 = w2 = 1", weights_label())
        pseudo = f"<h2>Pseudocode</h2><p>{e(PSEUDOCODE_NOTE)}</p>{pseudo}"

    # Collect results grouped by instance (keeps the order of the runs).
    data = {}
    for instance, results, method in runs:
        nodes, tours, size = load_runs(instance, results)
        problems = [check(t, nodes, size) for t in tours]
        valid = [i for i, p in enumerate(problems) if not p]
        scores = {i: objective(tours[i], nodes) for i in valid}
        name = os.path.splitext(os.path.basename(instance))[0]
        data.setdefault(name, []).append(
            dict(method=method, nodes=nodes, tours=tours, size=size,
                 problems=problems, valid=valid, scores=scores))

    all_stats = {}
    tables, sections = [], []
    for name, entries in data.items():
        stats = {}
        for en in entries:
            if en["valid"]:
                vals = list(en["scores"].values())
                stats[en["method"]] = (min(vals), max(vals), statistics.mean(vals))
        all_stats[name] = stats
        best_avg = min((v[2] for v in stats.values()), default=None)

        rows = []
        for en in entries:
            total = len(en["tours"])
            m = en["method"]
            if m not in stats:
                rows.append(f'<tr><td>{e(m)}</td><td colspan="4" class="bad">no valid solutions</td>'
                            f'<td>0 / {total}</td></tr>')
                continue
            mn, mx, avg = stats[m]
            delta = "best" if avg == best_avg else f"+{pct(avg, best_avg):.1f}%"
            rows.append(f"<tr><td>{e(m)}</td><td>{mn}</td><td>{mx}</td><td>{avg:.2f}</td>"
                        f"<td>{delta}</td><td>{len(en['valid'])} / {total}</td></tr>")
        tables.append(f"""<h3>{e(name)}</h3>
<table><tr><th>Method</th><th>Min</th><th>Max</th><th>Average</th><th>Avg vs best avg</th><th>Valid runs</th></tr>
{"".join(rows)}
</table>""")

        parts = [f"<h2>Instance {e(name)}</h2>"]
        for en in entries:
            method, nodes, total = en["method"], en["nodes"], len(en["tours"])
            parts.append(f"<h3>{e(method)}</h3>")
            if not en["valid"]:
                parts.append(f'<p class="bad">All {total} runs were invalid, so there is no best solution to show. '
                             f'Example, run #0: {e("; ".join(en["problems"][0]))}.</p>')
                continue
            best = min(en["valid"], key=en["scores"].__getitem__)
            tour = en["tours"][best]
            excluded = total - len(en["valid"])
            note = f" {excluded} invalid run(s) were excluded from the statistics." if excluded else ""
            parts.append(f"""<p>Best of {len(en['valid'])} valid runs: run #{best} with objective <b>{en['scores'][best]}</b>.{note}</p>
{svg_plot(nodes, tour)}
<h4>Best solution (node indices, from 0)</h4>
<pre>{", ".join(map(str, tour))}</pre>""")
        sections.append("<section>" + "\n".join(parts) + "</section>")

    conclusions = """<h2>Conclusions</h2>
<p>When testing the weights for weighted sum it turned out that the 1:1.5 ratio was the best.</p>
<p>Across both instances, the heuristics with a built-in cost-aware criterion win. Greedy cycle with the weighted sum is best on TSPA, and nearest neighbor (any position) with the weighted sum is best on TSPB. Plain greedy cycle and nearest neighbor with insertion at any position come within a few percent of the best on both.</p>
<p>The ranking is not identical across instances. On TSPA the greedy cycle variants lead. On TSPB the nearest neighbor variants are stronger and less stable. So no single method dominates, but the regret is a reliable heuristic.</p>"""

    src = (f'<p>Source code: <a href="{e(source)}">{e(source)}</a></p>' if source else "")
    inst_names = ", ".join(data)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TSP greedy regret heuristics report</title>
<style>
 body {{ font-family: system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem; color: #222; }}
 table {{ border-collapse: collapse; width: 100%; }}
 th, td {{ border: 1px solid #ccc; padding: .4rem .6rem; text-align: right; }}
 th:first-child, td:first-child {{ text-align: left; }}
 th {{ background: #f2f2f2; }}
 .plot {{ width: 100%; max-width: 640px; border: 1px solid #ddd; background: #fff; }}
 pre {{ white-space: pre-wrap; background: #f6f6f6; padding: .6rem; }}
 .legend {{ font-size: .9rem; color: #555; margin-top: .3rem; }}
 .bar {{ display: inline-block; width: 90px; height: 10px; vertical-align: middle;
         background: linear-gradient(to right, rgb(255,220,60), rgb(135,0,0)); }}
 .bad {{ color: #b42318; font-weight: 600; }}
 section {{ margin-top: 2.5rem; }}
</style></head><body>
<h1>Greedy regret heuristics report</h1>
<h2>Paweł Charkiewicz 160288, Piotr Franc 160306</h2>
<p>Objective = cycle length (Euclidean, rounded to nearest integer) + sum of selected node costs. Lower is better.</p>
{pseudo}
{weights_section()}
<h2>Computational experiment</h2>
<p>Instances: {e(inst_names)}. The comparison tables include the results of the previous methods (random,
nearest neighbor, greedy cycle) together with the new regret-based methods. The weighted sum uses the ratio
w1 : w2 = {WEIGHTS[0]} : {WEIGHTS[1]}. The last column shows how much worse the average is than the best average on that instance.</p>
{"".join(tables)}
{"".join(sections)}
{src}
{conclusions}
</body></html>"""


def _export_pdf(html_doc, output_path):
    output_path = os.path.abspath(output_path)
    try:
        from weasyprint import HTML
        HTML(string=html_doc).write_pdf(output_path)
        return
    except Exception:
        pass

    dirpath = os.path.dirname(output_path) or "."
    if not os.path.isdir(dirpath):
        os.makedirs(dirpath, exist_ok=True)

    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as fh:
        fh.write(html_doc)
        tmp_html = fh.name
    try:
        browsers = [
            "google-chrome",
            "chromium",
            "chromium-browser",
            "chrome",
            "msedge",
        ]
        for browser in browsers:
            browser_path = shutil.which(browser)
            if not browser_path:
                continue
            try:
                subprocess.run(
                    [
                        browser_path,
                        "--headless=new",
                        "--disable-gpu",
                        "--no-sandbox",
                        "--print-to-pdf=" + output_path,
                        f"file://{tmp_html}",
                    ],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                return
            except (OSError, subprocess.CalledProcessError):
                continue
        raise RuntimeError(
            "No PDF export backend is available. Install weasyprint or a Chromium/Chrome browser "
            "for headless PDF export."
        )
    finally:
        if os.path.exists(tmp_html):
            os.unlink(tmp_html)


def _self_check():
    sq = [(0, 0, 1), (3, 0, 1), (3, 4, 1), (0, 4, 1)]
    assert objective([0, 1, 2, 3], sq) == 3 + 4 + 3 + 4 + 4
    assert objective([0, 2], sq) == 5 + 5 + 2
    assert check([0, 0], sq, 2) == ["1 duplicate node(s)"]
    assert check([0, 1], sq, 2) == []


if __name__ == "__main__":
    _self_check()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", nargs=3, action="append", metavar=("INSTANCE", "RESULTS", "METHOD"),
                   help="repeatable; defaults to DEFAULT_RUNS")
    p.add_argument("--source", default="https://github.com/CodeSencor/evolutionary-computation", help="link to source code ('' to omit)")
    p.add_argument("-o", "--output", default="report.html")
    p.add_argument("--pdf", action="store_true", help="export the report as a PDF instead of HTML")
    a = p.parse_args()

    report_html = build_report(a.run or DEFAULT_RUNS, a.source)
    output_path = a.output
    if a.pdf:
        if output_path.lower().endswith(".html"):
            output_path = os.path.splitext(output_path)[0] + ".pdf"
        elif not output_path.lower().endswith(".pdf"):
            output_path = output_path + ".pdf"

    if output_path.lower().endswith(".pdf"):
        _export_pdf(report_html, output_path)
        print(f"Wrote {output_path}")
    else:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report_html)
        print(f"Wrote {output_path}")