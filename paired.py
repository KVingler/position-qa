"""按题比较两种提示。默认读取仓库中去掉问答文本的实测记录。"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("scores.csv")
d = pd.read_csv(path)
positions = [1, 3, 5, 8, 10]
expected = {("closed", 0), ("oracle", 0)} | {
    (mode, p) for mode in ["end", "both"] for p in positions
}
assert set(zip(d["mode"], d.pos)) == expected
assert d[["hit", "em"]].isin([0, 1]).all().all()
assert not d.duplicated(["line", "mode", "pos"]).any()
assert d.groupby("line").size().eq(12).all()
print(len(d), "rows, max tokens", d.tokens.max())
print(d.groupby(["mode", "pos"])[["hit", "em"]].mean()*100)
for metric in ("hit", "em"):
    wide = d.pivot(index="line", columns=["mode", "pos"], values=metric)
    a, b = (wide[m][positions] for m in ("end", "both"))
    print(metric, "closed vs oracle")
    print(pd.crosstab(wide["closed", 0], wide["oracle", 0]))
    loss = []
    for m, x in [("end", a), ("both", b)]:
        print(m, "hits per question", x.sum(axis=1).value_counts().sort_index().to_dict())
        print("Only first", ((x.sum(axis=1)==1) & (x[1]==1)).sum())
        print("Oracle vs number of hits")
        print(pd.crosstab(wide["oracle", 0], x.sum(axis=1)))
        loss.append(50*(x[1]+x[10]-2*x[5]))
    change = b-a
    print("Gains", (change>0).sum().tolist(), "losses", (change<0).sum().tolist())
    print("Average scores (%)", a.mean().mean()*100, b.mean().mean()*100)
    print("Change in hits per question", change.sum(axis=1).value_counts().sort_index().to_dict())
    print("D (end, both)", *(x.mean() for x in loss))
    diff = loss[0]-loss[1]
    samples = np.random.default_rng(42).choice(diff.to_numpy(), (1000,len(diff))).mean(axis=1)
    print("D(end) - D(both)", diff.mean(), "95% CI", np.percentile(samples,[2.5,97.5]))
