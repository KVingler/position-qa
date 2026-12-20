"""Verify exported Kaggle scores against raw responses and paired source IDs."""
from pathlib import Path
import ast
import json
import numpy as np
import pandas as pd
from position_qa import score, POS

root = Path("qwen_results")
df = pd.read_csv(root / "predictions.csv", keep_default_na=False)
assert len(df) == 1200 and df.line.nunique() == df.question.nunique() == 100
assert df.tokens.between(1,4096).all()
expected = {("closed",0),("oracle",0)} | {(m,p) for m in ("end","both") for p in POS}
for line, block in df.groupby("line"):
    assert len(block) == 12 and block.question.nunique() == block.answers.nunique() == 1
    assert set(zip(block["mode"],block.pos)) == expected
    records = json.loads((root/f"line_{line}.json").read_text("utf8"))["records"]
    assert len(records) == 12
    for r, raw in zip(block.itertuples(),records):
        assert (r.line,r.mode,r.pos,r.prediction,r.tokens) == tuple(raw[k] for k in ("line","mode","pos","prediction","tokens"))
        assert ast.literal_eval(r.answers) == raw["answers"]
        assert score(r.prediction, raw["answers"]) == (r.hit,r.em)
rates = df.groupby(["mode","pos"])[["hit","em"]].sum()
assert np.allclose(rates, pd.read_csv(root/"rates.csv",index_col=[0,1]).sort_index())
print(rates)
print("max tokens", df.tokens.max(), "empty answers", (df.prediction=="").sum())
print("excluded", len(pd.read_csv(root/"rejected.csv")))
print((root/"config.json").read_text("utf8"))
print((root/"summary.txt").read_text("utf8"))
for metric in ["hit","em"]:
    d = {}
    for m in ["end","both"]:
        w = df[df["mode"]==m].pivot(index="line",columns="pos",values=metric)
        d[m] = 50*(w[1]+w[10]-2*w[5])
        print(metric,m,"D",d[m].mean(),"changed across positions", w[list(POS)].nunique(axis=1).gt(1).sum())
    delta = d["end"]-d["both"]
    draws = np.random.default_rng(42).integers(0,100,(1000,100))
    print("paired",delta.mean(),np.percentile(delta.to_numpy()[draws].mean(axis=1),[2.5,97.5]))
print("Verified all 1200 records")
