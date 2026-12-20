"""Offline engineering controls only. No Qwen inference."""
from position_qa import *
from sklearn.feature_extraction.text import TfidfVectorizer
from tempfile import TemporaryDirectory


def examples():
    rng = random.Random(SEED)
    for i in range(100):
        codes = rng.sample(range(1000, 9999), 10)
        docs = [dict(title="Course notice", text=f"Course CS{i:03}{j} uses room {c}.",
                     isgold=j==0, score=99999) for j, c in enumerate(codes)]
        yield dict(question=f"Which room does course CS{i:03}0 use?",
                   answers=[str(codes[0])], ctxs=docs)


def retrieve(question, docs):
    if not docs:
        return ""
    x = TfidfVectorizer().fit_transform([question]+[d["text"] for d in docs])
    best = int((x[1:] @ x[0].T).toarray().argmax())
    return re.search(r"room (\d+)", docs[best]["text"])[1]


def check():
    assert score("The Paris.", ["Paris"]) == (1,1)
    assert score("Paris or Lyon", ["Paris"]) == (1,0)
    assert score("", ["a"]) == (0,0)
    items = list(examples())
    class Dummy:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]
        def encode(self, text, **kwargs):
            return [1]*4097 if "Document [10]" in text and "CS0000" in text else [1]
    with TemporaryDirectory() as tmp:
        f = Path(tmp)/"test.gz"
        with gzip.open(f, "wt") as stream:
            for item in items[:4]:
                print(json.dumps(item), file=stream)
        chosen = sample(f, Dummy(), 3, Path(tmp))
        assert sorted(i for i, _, _ in chosen) == [2,3,4]
    for split in (False, True):
        folder = Path("control_split" if split else "control_full")
        folder.mkdir(exist_ok=True)
        rows = []
        for line, item in enumerate(items,1):
            q = item["question"]
            for mode, pos, docs in variants(item):
                text = prompt(q, mode, docs)
                assert text.count(q) == 1+(mode=="both") and "isgold" not in text
                if pos:
                    assert docs[pos-1]["isgold"]
                    assert [d for d in docs if not d["isgold"]] == item["ctxs"][1:]
                visible = docs[:2]+docs[-2:] if split and pos else docs
                pred = retrieve(q, visible)
                hit, em = score(pred, item["answers"])
                assert hit == int(bool(docs) and (not split or pos in (0,1,10)))
                rows.append(dict(line=line, mode=mode, pos=pos, question=q,
                                 prediction=pred, answers=item["answers"], hit=hit, em=em))
        assert len(rows)==1200
        pd.DataFrame(rows).to_csv(folder/"predictions.csv", index=False)
        analyze(rows, folder, "Synthetic | TF-IDF | "+("first & last two" if split else "all documents"))


if __name__ == "__main__":
    check()

