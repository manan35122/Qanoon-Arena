import json, glob
def h(d, p=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from h(v, p + k + ".")
        elif "hash" in k.lower():
            yield p + k, str(v)[:10]
for f in sorted(glob.glob("results/G31_*_dev_*.json")):
    print(f.split("\\")[-1], dict(h(json.load(open(f)))))
