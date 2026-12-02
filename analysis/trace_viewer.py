import json, glob, sys
cfg, seed, sid, turn = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
f = glob.glob(f"traces/G31_{cfg}_dev_s{seed}_*.jsonl")[0]
spans = [json.loads(l) for l in open(f, encoding="utf-8")]
A = lambda s: s.get("attributes", s)
root = next(s for s in spans if s["name"] == "turn" and A(s).get("session_id") == sid and int(A(s).get("turn", -1)) == turn)
print("USER:", A(root).get("user_msg"))
for s in spans:
    if s.get("parent_id") == root["span_id"]:
        a = A(s)
        keys = ("text", "doc_ids", "raw_output", "citations", "abstain", "stored", "summary", "search", "ungrounded", "not_in_corpus")
        print("\n==", s["name"], {k: a[k] for k in keys if k in a} or a)
print("\nFINAL:", A(root).get("answer"))
dev = {x["session_id"]: x for x in map(json.loads, open("harness/data/dev.jsonl", encoding="utf-8"))}
g = dev[sid]["turns"][turn - 1]["gold"]
print("\nGOLD:", g and {k: g[k] for k in ("answer", "citations", "abstain")})
