import json, glob, os
from collections import defaultdict
A = lambda s: s.get("attributes", s)
runs = defaultdict(list)
for f in sorted(glob.glob("traces/G31_*_dev_s*.jsonl")):
    config = os.path.basename(f).split("_")[1]
    spans = [json.loads(l) for l in open(f, encoding="utf-8")]
    turns = [s for s in spans if s["name"] == "turn"]
    mws = [s for s in spans if s["name"] == "memory_write"]
    n = len(turns)
    lat = [t.get("latency_ms") or A(t).get("latency_ms", 0) for t in turns]
    items = [i for s in mws for i in A(s).get("items", [])]
    summ = [i for i in items if i.get("stored") == "summary"]
    skip = [i for i in items if str(i.get("stored", "")).startswith("skipped")]
    runs[config].append(dict(
        n=n,
        tin=sum(A(t).get("tokens_in", 0) for t in turns) / n,
        tout=sum(A(t).get("tokens_out", 0) for t in turns) / n,
        lat=sum(lat) / n / 1000,
        hours=sum(lat) / 3.6e6,
        mw=sum((s.get("latency_ms") or 0) for s in mws) / max(1, len(mws)) / 1000,
        summ=len(summ), skip=len(skip),
        fb=sum(1 for i in summ if i.get("fallback")),
        stok=sum(i.get("summary_tokens", 0) for i in summ) / max(1, len(summ))))
m = lambda c, k: sum(r[k] for r in runs[c]) / len(runs[c])
print("%-6s %5s %7s %7s %8s %8s %7s %6s %6s %4s %6s" % ("config","turns","tok_in","tok_out","s/turn","mem_wr_s","hours","summ","skip","fb","sumtok"))
for c in ["M0+A0","M0+A1","M1+A0","M1+A1"]:
    print("%-6s %5.0f %7.0f %7.0f %8.2f %8.2f %7.2f %6.0f %6.0f %4.1f %6.0f" % (c, m(c,"n"), m(c,"tin"), m(c,"tout"), m(c,"lat"), m(c,"mw"), m(c,"hours"), m(c,"summ"), m(c,"skip"), m(c,"fb"), m(c,"stok")))
