import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RO_DIR = ROOT / "results/roles_and_overlap"
RES_DIR = ROOT / "results"
DATASETS = ["cifar10", "eurosat", "pets", "dtd", "food101", "cifar100"]
BASE16 = [
    "random", "conf", "entropy", "margin", "clipfilter",
    "ccs", "mtg", "moderate", "typiclust", "probcover", "herding", "kmeans",
    "actgen", "tada", "libags", "badge",
]


def best_leader(d):
    path = RES_DIR / d / "syn5_p0_test.jsonl"
    raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    dedup = {}
    for r in raw:
        dedup[(r["method"], r["seed"], r.get("pool", 0), r["budget"])] = r
    df = pd.DataFrame(list(dedup.values()))
    sub = df[df.method.isin(BASE16)].groupby("method").acc.mean()
    assert len(sub) == 16
    return str(sub.idxmax())


def main():
    meta = json.loads((RO_DIR / "reserve_overlap.json").read_text(encoding="utf-8"))
    assert set(meta) == set(DATASETS)
    out = []
    nedit = 0
    for d in DATASETS:
        row = meta[d]
        assert row["edits"] == 2 * row["naux"] and not row["edit_test"]
        nedit += row["edits"]
        items = row["matches"]
        held = {j for _, a in items.items() for j in a["test"]}
        test_n = row["ntest"]
        ids = [p for p, a in items.items() if a["aux"] and a["pool"]]
        reserve = {i for p in ids for i in items[p]["pool"]}
        assert row["nshared"] == len(ids)
        contaminated = row["draws_with_aux_pixels"]["5"]
        for i in range(20):
            with np.load(RO_DIR / "choices" / f"{d}-{i:02}.npz") as z:
                assert set(z["support"].tolist()) & reserve == set(contaminated.get(str(i), []))
        clean_ids = [i for i in range(20) if str(i) not in contaminated]
        def_key = "25" if d in ("cifar10", "eurosat") else "10"
        item = dict(
            dataset=d,
            edits=row["edits"],
            distinct_edits=row["distinct_edits"],
            test_matches=len(held),
            shared_aux_support=len(ids),
            clean_draws=len(clean_ids),
            default_clean_draws=20 - len(row["draws_with_aux_pixels"][def_key]),
        )
        if held:
            keep_path = RO_DIR / f"keep_{d}.npy"
            if not keep_path.exists():
                raise FileNotFoundError(f"Missing {keep_path}; run audit_reserve.py first.")
            ok = np.load(keep_path)
            assert len(ok) == test_n and int((~ok).sum()) == len(held)
            leader = best_leader(d)
            clean_path = RO_DIR / f"clean_{d}.jsonl"
            if not clean_path.exists():
                raise FileNotFoundError(f"Missing {clean_path}; run exact_sensitivity.py {d} first.")
            df = pd.read_json(clean_path, lines=True, precise_float=True)
            budgets = (5, 10, 25, 50) if d in ("cifar10", "eurosat") else (2, 5, 10, 25)
            assert len(df) == 320 and set(df.method) == {leader, "mtg_k"}
            assert not df.duplicated(["method", "pool", "seed", "budget"]).any()
            assert set(df.pool) == {0, 1} and set(df.budget) == set(budgets)
            clean = df.groupby(["seed", "method"]).clean.mean().unstack() * 100.0
            z_diff = clean["mtg_k"] - clean[leader]
            assert len(z_diff) == 20 and z_diff.notna().all()
            item.update(original_best=leader, test_only=float(z_diff.mean()), both=float(z_diff.loc[clean_ids].mean()))
            diffs = []
            for i in clean_ids:
                with np.load(RO_DIR / "correct" / f"{d}-{i:02}.npz") as f:
                    def pct(m):
                        arrays = [np.unpackbits(f[f"{p}_{m}_{b}"])[:test_n] for p in range(2) for b in budgets]
                        return 100.0 * np.stack(arrays)[:, ok].mean()
                    a_val = pct("fixed")
                    diffs.append([a_val - pct("reference"), a_val - pct("balanced")])
            m_ref, m_bal = np.mean(diffs, axis=0)
            item.update(both_reference=float(m_ref), both_balanced=float(m_bal))
        out.append(item)
    add = pd.DataFrame(out)
    out_csv = RO_DIR / "reserve_screen.csv"
    add.to_csv(out_csv, index=False)
    print(add.round(4).to_string(index=False))
    print("No exact match with stored test crops across", nedit, "edits from the six original task pairs.")


if __name__ == "__main__":
    main()
