import json
ys = ("1860","1872","1882","1908","1877","1878")
n = t = 0
for l in open("harness/data/dev.jsonl", encoding="utf-8"):
    s = json.loads(l)
    for u in s["turns"]:
        g = u["gold"]
        if g and not g["abstain"]:
            t += 1
            ks = [k for kw in g["answer_keywords"] for k in kw.split("|") if k]
            if any(k in y for k in ks for y in ys):
                n += 1; print(s["session_id"], g["answer_keywords"])
print(n, "of", t, "gold turns have a keyword that sits inside a year")
