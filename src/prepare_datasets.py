import io
import sys
import urllib.request
from pathlib import Path
import numpy as np
from PIL import Image
from common import ROOT

RAW = ROOT / "data/raw"
OUT = ROOT / "data"

C100 = (
    "apple aquarium_fish baby bear beaver bed bee beetle bicycle bottle bowl boy bridge bus butterfly camel can castle "
    "caterpillar cattle chair chimpanzee clock cloud cockroach couch crab crocodile cup dinosaur dolphin elephant flatfish "
    "forest fox girl hamster house kangaroo keyboard lamp lawn_mower leopard lion lizard lobster man maple_tree motorcycle "
    "mountain mouse mushroom oak_tree orange orchid otter palm_tree pear pickup_truck pine_tree plain plate poppy porcupine "
    "possum rabbit raccoon ray road rocket rose sea seal shark shrew skunk skyscraper snail snake spider squirrel streetcar "
    "sunflower sweet_pepper table tank telephone television tiger tractor train trout tulip turtle wardrobe whale willow_tree "
    "wolf woman worm"
).split()


def load224(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = 224 / min(w, h)
    im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC)
    w, h = im.size
    l, t = (w - 224) // 2, (h - 224) // 2
    return np.asarray(im.crop((l, t, l + 224, t + 224)))


def save(name, xtr, ytr, xte, yte, names, template):
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT / f"{name}.npz",
        xtr=np.stack(xtr),
        ytr=np.array(ytr),
        xte=np.stack(xte),
        yte=np.array(yte),
        names=np.array(names),
        template=np.array(template),
    )
    print(name, len(xtr), len(xte), len(names), flush=True)


def cifar10():
    from torchvision.datasets import CIFAR10
    OUT.mkdir(parents=True, exist_ok=True)
    tr = CIFAR10(root=str(RAW / "cifar10"), train=True, download=True)
    te = CIFAR10(root=str(RAW / "cifar10"), train=False, download=True)
    np.save(OUT / "train_x.npy", np.asarray(tr.data, dtype=np.uint8))
    np.save(OUT / "train_y.npy", np.asarray(tr.targets, dtype=np.int64))
    np.save(OUT / "test_x.npy", np.asarray(te.data, dtype=np.uint8))
    np.save(OUT / "test_y.npy", np.asarray(te.targets, dtype=np.int64))
    print("cifar10", len(tr.data), len(te.data), 10, flush=True)


def cifar100():
    pq_dir = RAW / "hf/cifar100/cifar100"
    if (pq_dir / "train-00000-of-00001.parquet").exists():
        import pandas as pd
        def read_pq(split):
            t = pd.read_parquet(pq_dir / f"{split}-00000-of-00001.parquet")
            return [np.asarray(Image.open(io.BytesIO(b["bytes"])).convert("RGB")) for b in t.img], t.fine_label.tolist()
        xtr, ytr = read_pq("train")
        xte, yte = read_pq("test")
    else:
        from torchvision.datasets import CIFAR100
        tr = CIFAR100(root=str(RAW / "cifar100"), train=True, download=True)
        te = CIFAR100(root=str(RAW / "cifar100"), train=False, download=True)
        xtr, ytr = list(tr.data), list(tr.targets)
        xte, yte = list(te.data), list(te.targets)
    save("cifar100", xtr, ytr, xte, yte, [c.replace("_", " ") for c in C100], "a photo of a {}.")


def pets():
    candidates = [RAW / "pets", RAW / "oxford-iiit-pet"]
    d = next((p for p in candidates if (p / "annotations/trainval.txt").exists()), None)
    if d is None:
        from torchvision.datasets import OxfordIIITPet
        OxfordIIITPet(root=str(RAW), split="trainval", download=True)
        d = RAW / "oxford-iiit-pet"

    def read(split):
        rows = [l.split() for l in (d / f"annotations/{split}.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
        return [r[0] for r in rows], [int(r[1]) - 1 for r in rows]

    tv, ytv = read("trainval")
    te, yte = read("test")
    names = {}
    for n, y in zip(tv, ytv):
        names[y] = " ".join(n.split("_")[:-1])
    save(
        "pets",
        [load224(d / f"images/{n}.jpg") for n in tv],
        ytv,
        [load224(d / f"images/{n}.jpg") for n in te],
        yte,
        [names[i] for i in range(37)],
        "a photo of a {}, a type of pet.",
    )


def eurosat():
    candidates = [RAW / "eurosat/EuroSAT_RGB", RAW / "eurosat/2750", RAW / "EuroSAT_RGB"]
    root = next((p for p in candidates if p.is_dir() and any(p.iterdir())), None)
    if root is None:
        from torchvision.datasets import EuroSAT
        EuroSAT(root=str(RAW), download=True)
        root = RAW / "eurosat/2750"
    cls = sorted(p.name for p in root.iterdir() if p.is_dir())
    pretty = {
        "AnnualCrop": "annual crop land",
        "Forest": "forest",
        "HerbaceousVegetation": "herbaceous vegetation land",
        "Highway": "highway or road",
        "Industrial": "industrial buildings",
        "Pasture": "pasture land",
        "PermanentCrop": "permanent crop land",
        "Residential": "residential buildings",
        "River": "river",
        "SeaLake": "sea or lake",
    }
    rng = np.random.default_rng(0)
    xtr, ytr, xte, yte = [], [], [], []
    for i, c in enumerate(cls):
        files = sorted((root / c).glob("*.jpg"))
        perm = rng.permutation(len(files))
        for k, j in enumerate(perm):
            im = np.asarray(Image.open(files[j]).convert("RGB"))
            (xte if k < 500 else xtr).append(im)
            (yte if k < 500 else ytr).append(i)
    save("eurosat", xtr, ytr, xte, yte, [pretty[c] for c in cls], "a centered satellite photo of {}.")


def dtd():
    candidates = [RAW / "dtd", RAW / "dtd/dtd"]
    root = next((p for p in candidates if (p / "labels/train1.txt").exists()), None)
    if root is None:
        from torchvision.datasets import DTD
        DTD(root=str(RAW), split="train", download=True)
        root = RAW / "dtd/dtd"

    def read(split):
        return [l.strip() for l in (root / f"labels/{split}1.txt").read_text(encoding="utf-8").splitlines() if l.strip()]

    trv = read("train") + read("val")
    te = read("test")
    cls = sorted({p.split("/")[0] for p in trv})
    save(
        "dtd",
        [load224(root / "images" / p) for p in trv],
        [cls.index(p.split("/")[0]) for p in trv],
        [load224(root / "images" / p) for p in te],
        [cls.index(p.split("/")[0]) for p in te],
        [c.replace("_", " ") for c in cls],
        "a photo of a {} texture.",
    )


def food101():
    candidates = [RAW / "food101/food-101", RAW / "food-101"]
    root = next((p for p in candidates if (p / "meta/classes.txt").exists()), None)
    if root is None:
        from torchvision.datasets import Food101
        Food101(root=str(RAW), split="train", download=True)
        root = RAW / "food-101"
    cls = [l.strip() for l in (root / "meta/classes.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = np.random.default_rng(0)

    def read(split, n=None):
        xs, ys = [], []
        rows = [l.strip() for l in (root / f"meta/{split}.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
        for i, c in enumerate(cls):
            r = sorted(x for x in rows if x.split("/")[0] == c)
            if n:
                r = [r[j] for j in sorted(rng.permutation(len(r))[:n])]
            for x in r:
                xs.append(load224(root / f"images/{x}.jpg"))
                ys.append(i)
        return xs, ys

    xtr, ytr = read("train", 300)
    xte, yte = read("test")
    save("food101", xtr, ytr, xte, yte, [c.replace("_", " ") for c in cls], "a photo of {}, a type of food.")


def cifar101():
    OUT.mkdir(parents=True, exist_ok=True)
    d = RAW / "cifar101"
    d.mkdir(parents=True, exist_ok=True)
    base_url = "https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/"
    for src_name, dst_name in [
        ("cifar10.1_v6_data.npy", "cifar101_data.npy"),
        ("cifar10.1_v6_labels.npy", "cifar101_labels.npy"),
    ]:
        local = d / src_name
        if not local.exists():
            urllib.request.urlretrieve(base_url + src_name, local)
        arr = np.load(local)
        if dst_name.endswith("labels.npy"):
            arr = arr.astype(np.int64)
        np.save(OUT / dst_name, arr)
    print("cifar101", 2000, flush=True)


if __name__ == "__main__":
    targets = sys.argv[1:] or ["cifar10", "cifar100", "pets", "eurosat", "dtd", "food101", "cifar101"]
    for name in targets:
        globals()[name]()
