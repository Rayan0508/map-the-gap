import sys, time
import numpy as np, torch, timm
from common import CACHE, load_cifar, load_data, feat_path

model = timm.create_model("resnet50", pretrained=True, num_classes=0).cuda().eval().half()
cfg = model.pretrained_cfg
mean = torch.tensor(cfg["mean"], device="cuda").view(1, 3, 1, 1).half()
std = torch.tensor(cfg["std"], device="cuda").view(1, 3, 1, 1).half()


@torch.no_grad()
def embed(x, bs=500):
    out = []
    for b in range(0, len(x), bs):
        t = torch.from_numpy(x[b : b + bs]).cuda().permute(0, 3, 1, 2).half() / 255
        t = torch.nn.functional.interpolate(t, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
        out.append(model((t - mean) / std).float().cpu().numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    what = sys.argv[1]
    t0 = time.time()
    if what == "realtask":
        task = sys.argv[2]
        xtr, _, xte, _ = load_data(task)
        for split, x in [("train", xtr), ("test", xte)]:
            fp = feat_path(task, split)
            fp.parent.mkdir(parents=True, exist_ok=True)
            np.save(fp, embed(x).astype(np.float32))
    elif what == "real":
        xtr, _, xte, _ = load_cifar()
        (CACHE / "feat").mkdir(parents=True, exist_ok=True)
        np.save(CACHE / "feat/train.npy", embed(xtr).astype(np.float32))
        np.save(CACHE / "feat/test.npy", embed(xte).astype(np.float32))
    else:
        task = sys.argv[2]
        sub = sys.argv[3] if len(sys.argv) > 3 else "gen"
        d = np.load(CACHE / task / sub / "all.npz")
        np.save(CACHE / task / sub / "feat.npy", embed(d["im32"]).astype(np.float32))
    print(what, "done", time.time() - t0, "s")
