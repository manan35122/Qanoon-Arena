import csv, glob, random
random.seed(31)
def num(x):
    try: return float(x)
    except: return None
rows = []
for f in sorted(glob.glob("results/G31_*_dev_s*.csv")):
    for r in csv.DictReader(open(f, encoding="utf-8")):
        code = why = None
        if num(r.get("parse_ok")) == 0: code, why = "E8", "reply was not valid JSON"
        elif num(r.get("abstain_expected")) == 1 and num(r.get("abstained")) == 0: code, why = "E6", "answered, should have refused"
        elif num(r.get("abstain_expected")) == 0 and num(r.get("abstained")) == 1: code, why = "E7", "refused, could have answered"
        elif (num(r.get("ungrounded_cites")) or 0) > 0: code, why = "E5", "cited a document it never saw"
        elif num(r.get("memory_recall")) == 0: code, why = "E3", "memory-dependent turn answered wrongly"
        elif num(r.get("correct")) == 0: code, why = "E1", "wrong answer, right document probably not found"
        if code:
            rows.append(dict(config=r["config"], seed=r["seed"], session_id=r["session_id"], turn=r["turn"],
                             code=code, secondary_code="", note="DRAFT: " + why + " - check the trace"))
out = []
for cfg in sorted({r["config"] for r in rows}):
    pool = [r for r in rows if r["config"] == cfg]
    bycode = {}
    for r in pool: bycode.setdefault(r["code"], []).append(r)
    for v in bycode.values(): random.shuffle(v)
    picked = []
    while len(picked) < 15 and any(bycode.values()):
        for k in sorted(bycode):
            if bycode[k] and len(picked) < 15: picked.append(bycode[k].pop())
    out += picked
with open("errors_draft.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["config","seed","session_id","turn","code","secondary_code","note"])
    w.writeheader(); w.writerows(out)
from collections import Counter
print(len(out), "rows;", Counter(r["code"] for r in out))
