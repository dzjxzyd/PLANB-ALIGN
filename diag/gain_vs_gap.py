"""Where does an aligned model gain? (extra analysis for the final report; reads pepbench_long.csv only)

For the 22 natural classification sets: gain = aligned model minus B0, gap = P minus B0. Both contain the score of B0, so their correlation on the
same runs is too high by construction; here the gap comes from two splits and the gain from the other three (all 10 ways, averaged).
Also: how much the group average depends on single data sets, and how much of the gap to P is closed.
  python -m diag.gain_vs_gap [results folder]
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.collect import main_metric
from paths import NAT_CLS, NAT_REG, RESULTS

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS
t = main_metric(pd.read_csv(folder / "pepbench_long.csv"))
w = t[t["protocol"] != "probe"].pivot_table(index=["dataset", "fold_seed"], columns="model_tag", values="value")
size = t.drop_duplicates("dataset").set_index("dataset")[["n_train", "n_valid", "n_test"]].sum(axis=1)
for m in ("B1", "B1-noRet"):
    gain, gap = ((w[a] - w["B0"]).loc[NAT_CLS].unstack("fold_seed") for a in (m, "P"))
    if gain.isna().any(axis=None):
        print(m, "is not complete"); continue
    r = [np.corrcoef(gap[list(two)].mean(axis=1), gain[[k for k in range(5) if k not in two]].mean(axis=1))[0, 1] for two in itertools.combinations(range(5), 2)]
    print(f"\n{m} minus B0, 22 natural classification sets: mean {gain.mean(axis=1).mean():+.2f}, median {gain.mean(axis=1).median():+.2f}, "
          f"closed part of the gap to P {100 * gain.mean().mean() / gap.mean().mean():.0f} %")
    print(f"correlation of gain with gap: same runs {np.corrcoef(gap.mean(axis=1), gain.mean(axis=1))[0, 1]:.2f}, separate splits {np.mean(r):.2f} ({min(r):.2f} to {max(r):.2f})")
    one = {d: gain.drop(d).mean().mean() for d in NAT_CLS}
    lo, hi = min(one, key=one.get), max(one, key=one.get)
    print(f"leaving one data set out: {one[lo]:+.2f} (without {lo}) to {one[hi]:+.2f} (without {hi})")
    big = [d for d in NAT_CLS if size[d] >= 2000]
    for name, s in ((f"{len(big)} sets with at least 2,000 peptides", big), (f"{22 - len(big)} smaller sets", [d for d in NAT_CLS if d not in big])):
        v, g = gain.loc[s].mean(), gap.loc[s].mean()
        print(f"{name}: gain {v.mean():+.2f}±{v.std(ddof=0):.2f}, gap of B0 to P {g.mean():.2f}, sets better {(gain.loc[s].mean(axis=1) > 0).sum()}/{len(s)}")
    x = pd.DataFrame({"peptides": size[NAT_CLS], "gap": gap.mean(axis=1), "gain": gain.mean(axis=1), "sd": gain.std(axis=1, ddof=0), "splits better": (gain > 0).sum(axis=1)})
    print(x.sort_values("gain", ascending=False).round(2).to_string())
