import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RO_DIR = ROOT / "results/roles_and_overlap"
TR_DIR = ROOT / "results/transfer_and_source"
RES_DIR = ROOT / "results"
DATASETS = ["cifar10", "eurosat", "pets", "dtd", "food101", "cifar100"]
BASELINES = [
    "random", "entropy", "margin", "badge", "ccs", "moderate", "herding",
    "kmeans", "typiclust", "probcover", "actgen", "tada", "mtg",
    "clipfilter", "conf", "libags",
]

reserve = json.loads((RO_DIR / "reserve_overlap.json").read_text(encoding="utf-8"))


def screen(d, item):
    with np.load(RO_DIR / "screen" / f"{d}.npz") as z:
        labels = z["testlabels"]
        n = len(labels)
        nearest = z["max_cosine"]
        ph = z["ph_distance"]
        exact = z["exact"]
        flagged = (ph <= 4) | (nearest >= 0.98) | exact
        counts = dict(
            tests=n,
            exact=int(sum(exact)),
            ph=int(sum(ph <= 4)),
            dino=int(sum(nearest >= 0.98)),
            flagged=int(sum(flagged)),
            shared_aux_support=int(item["nshared"]),
        )
    valid = np.array([str(i) not in item["draws_with_aux_pixels"]["5"] for i in range(20)])
    return ~flagged, valid, labels, counts


def decode(bits, n):
    x = np.unpackbits(bits)
    return x[:n].astype(np.int8)


def dino(d, labels):
    tab = pd.read_json(TR_DIR / f"{d}-transfer.jsonl", lines=True, precise_float=True)
    names = ["mtg_k", "random", "kmeans"]
    sub = tab[(tab.model == "dino") & tab.method.isin(names)]
    with np.load(TR_DIR / f"{d}-test.npz") as z:
        bits = z["ok"][sub.index]
    data = {key: np.zeros((20, len(labels)), np.int16) for key in names}
    for line, vec in zip(sub.itertuples(), bits, strict=True):
        data[line.method][line.seed] += decode(vec, len(labels))
    return {m: 50.0 * (data["mtg_k"] - data[m]) for m in names[1:]}


def best_leader(d):
    rows = [json.loads(l) for l in (RES_DIR / d / "syn5_p0_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dedup = {}
    for r in rows:
        dedup[(r["method"], r["seed"], r.get("pool", 0), r["budget"])] = r
    df = pd.DataFrame(list(dedup.values()))
    sub = df[df.method.isin(BASELINES)].groupby("method").acc.mean()
    assert len(sub) == 16
    return str(sub.idxmax())


def analyse(d):
    item = reserve[d]
    ok, keep, labels, counts = screen(d, item)
    n = len(labels)
    budgets = [5, 10, 25, 50] if d in ("cifar10", "eurosat") else [2, 5, 10, 25]
    best = best_leader(d)
    pred_names = list(dict.fromkeys([best, "random", "kmeans10", "kmeans10_gate"]))
    counts.update(dataset=d, draws=int(sum(keep)), leader=best)
    differences = {m: np.zeros((20, n), np.int16) for m in pred_names + ["reference"]}
    npairs = {m: 4 if m in ("kmeans10", "kmeans10_gate") else 8 for m in pred_names + ["reference"]}
    for i in range(20):
        fn = f"{d}-{i:02}.npz"
        with np.load(RO_DIR / "correct" / fn) as orig, np.load(RO_DIR / "refit_correct" / fn) as pred:
            for v, b in itertools.product((0, 1), budgets):
                a = decode(orig[f"{v}_fixed_{b}"], n)
                differences["reference"][i] += a - decode(orig[f"{v}_reference_{b}"], n)
                for m in pred_names:
                    if npairs[m] == 4 and b not in budgets[:2]:
                        continue
                    key = f"{v}_{m}_{b}"
                    if key not in pred.files:
                        raise KeyError(f"Missing {key} in {RO_DIR / 'refit_correct' / fn}; rerun refit.py for {d} (current leader={best}).")
                    hit = decode(pred[key], n)
                    differences[m][i] += a - hit
    metrics = {
        "leader": 100.0 * differences[best] / npairs[best],
        "random": 100.0 * differences["random"] / 8.0,
        "kmeans10": 100.0 * differences["kmeans10"] / 4.0,
        "kmeans10_gate": 100.0 * differences["kmeans10_gate"] / 4.0,
        "reference": 100.0 * differences["reference"] / 8.0,
    }
    metrics.update({"dino_" + k: val for k, val in dino(d, labels).items()})
    for key, x in metrics.items():
        counts["full_" + key] = float(x.mean())
        counts["screen_" + key] = float(x[keep][:, ok].mean())
    print(d, counts["draws"], counts["flagged"], "flagged", flush=True)
    return counts


if __name__ == "__main__":
    rows = [analyse(d) for d in DATASETS]
    df = pd.DataFrame(rows)
    out_csv = RO_DIR / "near_screen.csv"
    df.to_csv(out_csv, index=False)
    print("Saved", out_csv, flush=True)
