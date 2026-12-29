import pandas as pd, re, collections, sys
R = "/workspace/planb/data/PepBenchData/PepBenchData-50/"
for d in ["nc-antifungal", "nc-antibacterial", "nc-hemolytic", "nc-antimicrobial"]:
    h = pd.read_csv(R + d + "/helm.csv")["feature"]; y = pd.read_csv(R + d + "/label.csv")["feature"]; f = pd.read_csv(R + d + "/fasta.csv")["feature"]
    print(d, h.head(3).tolist(), h[y == 0].head(3).tolist())
    tail = h.str.replace(r"^[^$]*", "", regex=True); print(tail.str.slice(0, 30).value_counts().head(5).to_dict())
    def plain(s):
        body, conn = s.split("$")[0], s.split("$")[1]
        ch = body.split("|"); m = [x for c in ch for x in re.sub(r"^\w+\{|\}$", "", c).split(".")]
        return len(ch) == 1 and conn == "" and all(x in set("ACDEFGHIKLMNPQRSTVWY") for x in m)
    p = h.map(plain); print("unmodified linear: negatives %d/%d, positives %d/%d; rule accuracy %.3f" % (p[y == 0].sum(), (y == 0).sum(), p[y == 1].sum(), (y == 1).sum(), ((~p).astype(int) == y).mean()))
