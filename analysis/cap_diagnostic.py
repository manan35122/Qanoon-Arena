import json, glob
v = []
for f in glob.glob("traces/G31_M1+A1_dev_s*.jsonl"):
    for l in open(f, encoding="utf-8"):
        s = json.loads(l)
        if s["name"] == "memory_write":
            for i in (s.get("attributes", s).get("items") or []):
                if "summary_tokens" in i:
                    v.append(i["summary_tokens"])
print(len(v), "memory writes (M1+A1 dev, 3 seeds)")
for cap in (40, 60, 100, 200):
    print("cap", cap, "stored summaries over the cap: %.1f%%" % (100 * sum(1 for x in v if x > cap) / len(v)))
