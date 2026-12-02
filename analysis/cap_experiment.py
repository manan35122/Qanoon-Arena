import json, glob, os

def summary_tokens(trace_path):
    out = []
    for l in open(trace_path, encoding="utf-8"):
        s = json.loads(l)
        if s["name"] == "memory_write":
            for i in (s.get("attributes", s).get("items") or []):
                if "summary_tokens" in i:
                    out.append(i["summary_tokens"])
    return sorted(out)

def load(d, trace_glob=None):
    m = json.load(open(glob.glob(os.path.join(d, "*.json"))[0], encoding="utf-8"))
    traces = [f for f in glob.glob(trace_glob or os.path.join(d, "*.jsonl")) if ".pred." not in f]
    preds = glob.glob(os.path.join(d, "*.pred.jsonl"))
    return m, summary_tokens(traces[0]), (sum(1 for _ in open(preds[0], encoding="utf-8")) if preds else None)

runs = [("cap 40", "experiments/cap40", None),
        ("cap 100", "experiments/cap100", None),
        ("cap 200", "results", "traces/G31_M1+A1_dev_s13_*.jsonl")]
print("%-8s %7s %8s %8s %8s %8s %9s %6s %5s %7s" % ("setting", "score", "accuracy", "cite_f1", "abstain", "mem_rec", "tok/turn", "med", "max", "writes"))
for name, d, tg in runs:
    if name == "cap 200":
        m = json.load(open("results/G31_M1+A1_dev_s13.json", encoding="utf-8"))
        sm = summary_tokens(glob.glob(tg)[0]); n = None
    elif os.path.isdir(d):
        m, sm, n = load(d)
    else:
        print(name, "MISSING"); continue
    s = m["summary"]
    print("%-8s %7.2f %8.3f %8.3f %8.3f %8.3f %9.1f %6s %5s %7d" % (name, s["score"], s["accuracy"], s["citation_f1"], s["abstain_f1"], s["memory_recall"], s["tokens_per_turn"], sm[len(sm)//2] if sm else "-", sm[-1] if sm else "-", len(sm)))
    print("         manifest:", m.get("config"), m.get("split"), "seed", m.get("seed"), "sessions", m.get("n_sessions"), "adapter", m.get("adapter_hash"), "config", m.get("config_hash"), "| pred lines", n)
