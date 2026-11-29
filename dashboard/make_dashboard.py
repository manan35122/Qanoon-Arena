import json, glob, os
from collections import defaultdict

def find(d, key):
    if isinstance(d, dict):
        if key in d and not isinstance(d[key], (dict, list)):
            return d[key]
        for v in d.values():
            r = find(v, key)
            if r is not None:
                return r
    elif isinstance(d, list):
        for v in d:
            r = find(v, key)
            if r is not None:
                return r
    return None

ORDER = ["M0+A0", "M0+A1", "M1+A0", "M1+A1"]
COLORS = {"M0+A0": "#888780", "M0+A1": "#378ADD", "M1+A0": "#EF9F27", "M1+A1": "#1D9E75"}
PANELS = [
    ("score", "Composite score (0-100)", 1.0, 100.0, "{:.1f}"),
    ("tokens_per_turn", "Tokens per turn (answer call only)", 1.0, None, "{:.0f}"),
    ("latency_p50_ms", "Median latency per turn (seconds)", 0.001, None, "{:.1f}"),
    ("ungrounded_rate", "Ungrounded-citation rate", 1.0, None, "{:.2f}"),
]
KEYS = [p[0] for p in PANELS] + ["accuracy", "citation_f1", "abstain_f1", "memory_recall"]

runs = defaultdict(lambda: defaultdict(list))
for f in sorted(glob.glob("results/G31_*_dev_s*.json")):
    config = os.path.basename(f).split("_")[1]
    m = json.load(open(f, encoding="utf-8"))
    for k in KEYS:
        v = find(m, k)
        if v is not None:
            runs[config][k].append(float(v))

def stats(config, key, scale):
    v = [x * scale for x in runs[config].get(key, [])]
    return (sum(v) / len(v), min(v), max(v), len(v)) if v else None

def panel(key, title, scale, ymax, fmt):
    st = {c: stats(c, key, scale) for c in ORDER}
    top = ymax or max((s[2] for s in st.values() if s), default=1) * 1.2
    W, H, L, B, T = 420, 250, 40, 40, 30
    ph = H - B - T
    out = ['<svg viewBox="0 0 %d %d" width="100%%" role="img">' % (W, H)]
    out.append('<text x="%d" y="18" font-size="13" font-weight="600" fill="#2C2C2A">%s</text>' % (L, title))
    for i in range(5):
        y = T + ph - ph * i / 4
        out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#D3D1C7" stroke-width="0.5"/>' % (L, y, W - 10, y))
        out.append('<text x="%d" y="%.1f" font-size="10" text-anchor="end" fill="#5F5E5A">%s</text>' % (L - 4, y + 3, fmt.format(top * i / 4)))
    bw = 54
    gap = (W - L - 10 - bw * 4) / 5
    for i, c in enumerate(ORDER):
        x = L + gap + i * (bw + gap)
        s = st[c]
        if s:
            mean, lo, hi, n = s
            h = ph * mean / top
            out.append('<rect x="%.1f" y="%.1f" width="%d" height="%.1f" rx="3" fill="%s"/>' % (x, T + ph - h, bw, h, COLORS[c]))
            cx = x + bw / 2
            ylo, yhi = T + ph - ph * lo / top, T + ph - ph * hi / top
            out.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#2C2C2A" stroke-width="1.5"/>' % (cx, ylo, cx, yhi))
            out.append('<text x="%.1f" y="%.1f" font-size="11" text-anchor="middle" fill="#2C2C2A">%s</text>' % (cx, yhi - 4, fmt.format(mean)))
        out.append('<text x="%.1f" y="%d" font-size="11" text-anchor="middle" fill="#2C2C2A">%s</text>' % (x + bw / 2, H - 22, c))
    out.append('</svg>')
    return "".join(out)

def cell(config, key):
    s = stats(config, key, 1.0)
    return "%.3f (%.3f-%.3f)" % (s[0], s[1], s[2]) if s else "n/a"

rows = ""
for c in ORDER:
    n = len(runs[c].get("score", []))
    rows += "<tr><td><b>%s</b></td><td>%d</td>" % (c, n)
    rows += "".join("<td>%s</td>" % cell(c, k) for k in ["score", "accuracy", "citation_f1", "abstain_f1", "memory_recall", "tokens_per_turn", "latency_p50_ms", "ungrounded_rate"])
    rows += "</tr>"

html = """<!doctype html><html><head><meta charset="utf-8"><title>QanoonArena G31 dashboard</title>
<style>
body{font-family:system-ui,Arial,sans-serif;margin:24px;color:#2C2C2A;background:#fff}
h1{font-size:20px;margin:0 0 4px} p.sub{margin:0 0 16px;color:#5F5E5A;font-size:13px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.card{border:1px solid #D3D1C7;border-radius:8px;padding:10px}
table{border-collapse:collapse;font-size:12px;margin-top:16px;width:100%%}
td,th{border:1px solid #D3D1C7;padding:5px 7px;text-align:left}
th{background:#F1EFE8} .note{font-size:12px;color:#5F5E5A;margin-top:12px;line-height:1.5}
</style></head><body>
<h1>QanoonArena - group G31 - dev set, four versions x 3 seeds</h1>
<p class="sub">M0 = last 2 turns, M1 = rolling summary, A0 = base model, A1 = QLoRA fine-tuned. Bars: mean over seeds 13, 42, 2026. Whiskers: lowest to highest seed.</p>
<div class="grid">%s</div>
<table><tr><th>version</th><th>seeds</th><th>score</th><th>accuracy</th><th>citation F1</th><th>abstain F1</th><th>memory recall</th><th>tokens/turn</th><th>latency p50 (ms)</th><th>ungrounded rate</th></tr>%s</table>
<p class="note">Cells show the mean (lowest-highest seed). Whiskers are the seed range, not confidence intervals; the 95%% intervals are in summary_dev.txt.<br>
Tokens per turn count the answer call only. M1 makes an extra summary call per turn that the harness does not count in tokens; the latency figures do include it.<br>
Source: results/G31_*_dev_s*.json written by harness.evaluate.</p>
</body></html>""" % ("".join('<div class="card">%s</div>' % panel(*p) for p in PANELS), rows)

open("dashboard/dashboard.html", "w", encoding="utf-8").write(html)
print("%-7s %5s %7s %7s %9s %9s" % ("config", "seeds", "score", "tokens", "p50 ms", "ungr."))
for c in ORDER:
    g = lambda k: (stats(c, k, 1.0) or [float("nan")])[0]
    print("%-7s %5d %7.2f %7.1f %9.0f %9.3f" % (c, len(runs[c].get("score", [])), g("score"), g("tokens_per_turn"), g("latency_p50_ms"), g("ungrounded_rate")))
print("wrote dashboard/dashboard.html")
