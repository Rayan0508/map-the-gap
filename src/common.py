import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
SPLIT_SEED = 0
CIFAR_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

TASKS = {
    "cifar10": dict(classes=list(range(10)), n_aux=1000, n_val=500, n_test=1000),
    "pets": dict(
        data="pets",
        classes=list(range(37)),
        n_aux=60,
        n_val=18,
        n_test=None,
        n_real=10,
        budgets=[2, 5, 10, 25],
        post_n=25,
    ),
    "eurosat": dict(
        data="eurosat",
        classes=list(range(10)),
        n_aux=1000,
        n_val=300,
        n_test=None,
        n_real=25,
        budgets=[5, 10, 25, 50],
        post_n=50,
    ),
    "dtd": dict(
        data="dtd",
        classes=list(range(47)),
        n_aux=50,
        n_val=15,
        n_test=None,
        n_real=10,
        budgets=[2, 5, 10, 25],
        post_n=25,
    ),
    "food101": dict(
        data="food101",
        classes=list(range(101)),
        n_aux=100,
        n_val=50,
        n_test=None,
        n_real=10,
        budgets=[2, 5, 10, 25],
        post_n=25,
    ),
    "cifar100": dict(
        data="cifar100",
        classes=list(range(100)),
        n_aux=100,
        n_val=50,
        n_test=None,
        n_real=10,
        budgets=[2, 5, 10, 25],
        post_n=25,
    ),
}
for _t in ["cifar10"]:
    TASKS[_t].update(n_real=25, budgets=[5, 10, 25, 50], post_n=50)

_CACHE_DATA = {}


def load_data(task):
    d = TASKS[task].get("data")
    if d is None:
        return load_cifar()
    if d not in _CACHE_DATA:
        z = np.load(DATA / f"{d}.npz")
        _CACHE_DATA[d] = (z["xtr"], z["ytr"], z["xte"], z["yte"])
    return _CACHE_DATA[d]


def class_names(task):
    d = TASKS[task].get("data")
    if d is None:
        return [CIFAR_NAMES[c] for c in TASKS[task]["classes"]], "a photo of a {}."
    z = np.load(DATA / f"{d}.npz")
    return [str(x) for x in z["names"]], str(z["template"])


def feat_path(task, split, tag=""):
    d = TASKS[task].get("data")
    sub = f"feat_{tag}" if tag else "feat"
    return (CACHE / sub / f"{split}.npy") if d is None else (CACHE / task / f"{sub}_{split}.npy")


def load_cifar():
    return (
        np.load(DATA / "train_x.npy"),
        np.load(DATA / "train_y.npy"),
        np.load(DATA / "test_x.npy"),
        np.load(DATA / "test_y.npy"),
    )


def splits(task):
    cfg = TASKS[task]
    _, ytr, _, yte = load_data(task)
    rng = np.random.default_rng(SPLIT_SEED)
    out = {k: [] for k in ["aux", "val", "pool", "test"]}
    for c in cfg["classes"]:
        a, v = cfg["n_aux"], cfg["n_val"]
        idx = rng.permutation(np.flatnonzero(ytr == c))
        out["aux"].append(idx[:a])
        out["val"].append(idx[a : a + v])
        out["pool"].append(idx[a + v :])
        tidx = rng.permutation(np.flatnonzero(yte == c))
        out["test"].append(tidx if cfg["n_test"] is None else tidx[: cfg["n_test"]])
    out = {k: np.concatenate(v) for k, v in out.items()}
    remap = {c: i for i, c in enumerate(cfg["classes"])}
    lab = {k: np.array([remap[int(c)] for c in (ytr if k != "test" else yte)[v]]) for k, v in out.items()}
    return out, lab


def real_subset(task, n_real, seed):
    sp, lab = splits(task)
    rng = np.random.default_rng(10_000 + seed)
    sel = []
    for c in np.unique(lab["pool"]):
        ids = sp["pool"][lab["pool"] == c]
        sel.append(rng.choice(ids, n_real, replace=False))
    return np.concatenate(sel)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)
