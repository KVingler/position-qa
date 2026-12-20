"""Paired multi-document QA evaluation. Run with Python 3.10+."""
import gzip
import hashlib
import json
import os
import random
import re
import string
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

POS = (1, 3, 5, 8, 10)
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SEED = 42
LIMIT = 4096
ROOT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
NAME = "nq-open-10_total_documents_gold_at_0.jsonl.gz"


def dataset():
    if os.getenv("QA_DATA"):
        return Path(os.environ["QA_DATA"])
    for p in [ROOT / NAME, *Path("/kaggle/input").rglob(NAME)]:
        if p.is_file():
            return p
    tmp = ROOT / (NAME + ".part")
    url = "https://raw.githubusercontent.com/nelson-liu/lost-in-the-middle/main/qa_data/10_total_documents/"
    urllib.request.urlretrieve(url + NAME, tmp)
    with gzip.open(tmp, "rt", encoding="utf8") as f:
        json.loads(next(f))
    return tmp.replace(ROOT / NAME)


def normalize(s):
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def score(pred, answers):
    s = normalize(pred)
    keys = set(map(normalize, answers)) - {""}
    return int(any(k in s for k in keys)), int(s in keys)


def variants(item):
    docs = item["ctxs"]
    gold, = [d for d in docs if d.get("isgold") is True]
    other = [d for d in docs if d is not gold]
    if len(other) != 9 or not any(map(normalize, item["answers"])):
        raise ValueError("invalid documents or answers")
    yield "closed", 0, []
    yield "oracle", 0, [gold]
    for mode in ("end", "both"):
        for p in POS:
            yield mode, p, other[:p-1] + [gold] + other[p-1:]


def prompt(q, mode, docs):
    question = "Question: " + q
    parts = ["Give only the short answer to the question. Use the documents if provided."]
    if mode == "both":
        parts.append(question)
    parts.extend(f"Document [{i}] (Title: {d['title']}) {d['text']}"
                 for i, d in enumerate(docs, 1))
    return "\n\n".join(parts + [question])


def sample(path, tok, n, folder):
    with gzip.open(path, "rt", encoding="utf8") as f:
        lines = list(f)
    order = list(range(len(lines)))
    random.Random(SEED).shuffle(order)
    chosen, rejected, seen = [], [], set()
    for i in order:
        item = json.loads(lines[i])
        q = item["question"]
        try:
            if q in seen:
                raise ValueError("duplicate question")
            runs = []
            for mode, pos, docs in variants(item):
                message = [{"role": "user", "content": prompt(q, mode, docs)}]
                rendered = tok.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
                ids = tok.encode(rendered, add_special_tokens=False)
                if len(ids) > LIMIT:
                    raise ValueError(f"{mode}/{pos}: {len(ids)} tokens")
                runs.append((mode, pos, ids))
        except (KeyError, ValueError) as e:
            rejected.append((i+1, str(e)))
            continue
        seen.add(q)
        chosen.append((i+1, item, runs))
        if len(chosen) == n:
            break
    pd.DataFrame(rejected, columns=["line", "reason"]).to_csv(folder/"rejected.csv", index=False)
    if len(chosen) != n:
        raise RuntimeError(f"Only {len(chosen)} valid questions. Check rejected.csv")
    return chosen


def analyze(rows, folder, label):
    import matplotlib.pyplot as plt
    df = pd.DataFrame(rows)
    rates = df.groupby(["mode", "pos"])[["hit", "em"]].mean()*100
    rates.to_csv(folder/"rates.csv")
    print(rates.round(2))
    fig, ax = plt.subplots(figsize=(8, 4.3))
    losses, changes, notes = {}, [], [label, f"配对题数 {df.line.nunique()}"]
    for mode, color, marker in [("end", "#1458cf", "o"), ("both", "#df701e", "s")]:
        wide = df[df["mode"] == mode].pivot(index="line", columns="pos", values="hit")[list(POS)]
        assert wide.size == len(df)/12*5 and not wide.isna().any().any()
        ax.plot(POS, wide.mean()*100, marker=marker, color=color, label=mode, lw=2)
        losses[mode] = 100*((wide[1]+wide[10])/2-wide[5])
        notes.append(f"{mode} 中间损失 D = {losses[mode].mean():.2f} 个百分点")
        for end in (1, 10):
            diff = wide[end]-wide[5]
            notes.append(f"{end} → 5  对转错 {(diff==1).sum()}，错转对 {(diff==-1).sum()}，端点减中间 {100*diff.mean():.2f} 个百分点")
            for i in diff[diff != 0].index:
                changes.append(df[(df.line == i) & (df["mode"] == mode) &
                                  df.pos.isin([end, 5])].assign(endpoint=end))
    for mode, style in [("closed", ":"), ("oracle", "--")]:
        ax.axhline(rates.loc[(mode, 0), "hit"], ls=style, color="gray", label=mode)
    delta = (losses["end"]-losses["both"]).to_numpy()
    boot = np.random.default_rng(SEED).choice(delta, (1000, len(delta))).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    notes.append(f"D(end) − D(both) = {delta.mean():.2f} 个百分点，配对 bootstrap 95% 区间 [{lo:.2f}, {hi:.2f}]")
    report = "\n".join(notes)
    print(report)
    (folder/"summary.txt").write_text(report, encoding="utf8")
    (pd.concat(changes) if changes else df.head(0).assign(endpoint=None)).to_csv(folder/"changes.csv", index=False)
    ax.set(xticks=POS, ylim=(-5,105), xlabel="Gold document position", ylabel="Hit rate (%)", title=label)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5,-.14))
    fig.tight_layout()
    fig.savefig(folder/"positions.png", dpi=170)
    plt.close(fig)


def run(n=10):
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("CPU inference can be slow. Use a Kaggle GPU for the full run.")
    folder = ROOT/"qwen_results"
    folder.mkdir(exist_ok=True)
    source = dataset()
    model_id = os.getenv("QA_MODEL", MODEL)
    tok = AutoTokenizer.from_pretrained(model_id)
    selected = sample(source, tok, n, folder)
    torch.manual_seed(SEED)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16 if device=="cuda" else torch.float32
    ).to(device).eval()
    meta = dict(model=model_id, revision=getattr(model.config, "_commit_hash", None),
                data_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                seed=SEED, torch=torch.__version__, transformers=transformers.__version__,
                device=torch.cuda.get_device_name() if device=="cuda" else device, max_new_tokens=32)
    manifest = folder/"config.json"
    if manifest.exists() and json.loads(manifest.read_text("utf8")) != meta:
        raise RuntimeError("Configuration changed. Move qwen_results before restarting.")
    manifest.write_text(json.dumps(meta, indent=2), encoding="utf8")
    rows = []
    for j, (line, item, runs) in enumerate(selected, 1):
        cache = folder/f"line_{line}.json"
        key = hashlib.sha256(json.dumps(runs).encode()).hexdigest()
        if cache.exists():
            saved = json.loads(cache.read_text("utf8"))
            if saved["key"] != key:
                raise RuntimeError("Prompt changed. Move qwen_results before restarting.")
            records = saved["records"]
        else:
            records = []
            for mode, pos, ids in runs:
                x = torch.tensor([ids], device=device)
                with torch.inference_mode():
                    y = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                                       do_sample=False, max_new_tokens=32,
                                       pad_token_id=tok.eos_token_id)
                pred = tok.decode(y[0,len(ids):], skip_special_tokens=True).strip()
                records.append(dict(line=line, mode=mode, pos=pos, tokens=len(ids),
                                    question=item["question"], answers=item["answers"], prediction=pred))
            tmp = cache.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(key=key, records=records)), encoding="utf8")
            tmp.replace(cache)
        for r in records:
            r["hit"], r["em"] = score(r["prediction"], r["answers"])
        rows.extend(records)
        print(f"{j}/{n}", records[1]["question"], "=>", records[1]["prediction"], flush=True)
        if j == 10 and device == "cuda":
            print("Peak allocated GiB:", torch.cuda.max_memory_allocated()/2**30)
    pd.DataFrame(rows).to_csv(folder/"predictions.csv", index=False)
    analyze(rows, folder, f"Qwen2.5-1.5B-Instruct | n={n}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10)
    run(parser.parse_args().n)


