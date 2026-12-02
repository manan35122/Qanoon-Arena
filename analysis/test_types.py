import json, glob, os, collections
for f in sorted(glob.glob("results/G31_*_test_s*.pred.jsonl")):
    rows = [json.loads(l) for l in open(f, encoding="utf-8")]
    last = {}
    for r in rows:
        if r["session_id"] not in last or r["turn"] > last[r["session_id"]]["turn"]:
            last[r["session_id"]] = r
    by = collections.defaultdict(list)
    for sid, r in last.items():
        by[sid.split("-")[1]].append(r)
    print(os.path.basename(f).replace(".pred.jsonl", ""))
    for t in sorted(by):
        L = by[t]
        ab = sum(1 for r in L if r["answer"].get("abstain")) / len(L)
        ung = sum(1 for r in L if any(c.split("@")[0] not in {a.split("@")[0] for a in r.get("allowed_ids", [])} for c in r["answer"].get("citations", []))) / len(L)
        print("  %s n=%3d abstain=%.2f ungrounded=%.2f" % (t, len(L), ab, ung))
