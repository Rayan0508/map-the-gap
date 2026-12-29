import argparse, time
import numpy as np, torch
from PIL import Image
from common import ROOT, CACHE, TASKS, load_data, class_names, real_subset, save_json

p = argparse.ArgumentParser()
p.add_argument("task")
p.add_argument("--seeds", default="0-19")
p.add_argument("--k", type=int, default=10)
p.add_argument("--strength", type=float, default=0.5)
p.add_argument("--shard", default="0/1")
p.add_argument("--bs", type=int, default=16)
p.add_argument("--limit", type=int, default=0)
a = p.parse_args()
k_, n_ = map(int, a.shard.split("/"))
lo, hi = map(int, a.seeds.split("-"))
cfg = TASKS[a.task]
remap = {c: i for i, c in enumerate(cfg["classes"])}
xtr, ytr, _, _ = load_data(a.task)
names, template = class_names(a.task)
src = np.unique(np.concatenate([real_subset(a.task, cfg["n_real"], s) for s in range(lo, hi + 1)]))
jobs = [(int(i), v) for v in range(a.k) for i in src][k_::n_]
if a.limit:
    jobs = jobs[: a.limit]
from diffusers import StableDiffusionImg2ImgPipeline

pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    ROOT / "models/sd15",
    torch_dtype=torch.float16,
    variant="fp16",
    safety_checker=None,
    requires_safety_checker=False,
).to("cuda")
pipe.set_progress_bar_config(disable=True)
RES = xtr.shape[1]
out_im, times = [], []
t_all = time.time()
for b in range(0, len(jobs), a.bs):
    batch = jobs[b : b + a.bs]
    imgs_in = [Image.fromarray(xtr[i]).resize((512, 512), Image.BICUBIC) for i, _ in batch]
    prompts = [template.format(names[remap[int(ytr[i])]]) for i, _ in batch]
    gens = [torch.Generator("cuda").manual_seed(1_000_003 * v + i) for i, v in batch]
    torch.cuda.synchronize()
    t0 = time.time()
    imgs = pipe(
        prompt=prompts,
        image=imgs_in,
        strength=a.strength,
        guidance_scale=6.0,
        num_inference_steps=30,
        generator=gens,
    ).images
    torch.cuda.synchronize()
    times.append((time.time() - t0) / len(batch))
    out_im += [np.asarray(x.resize((RES, RES), Image.BICUBIC)) for x in imgs]
    if b // a.bs % 20 == 0:
        print(f"{b + len(batch)}/{len(jobs)} {times[-1]:.3f}s/img", flush=True)
print(f"jobs {len(jobs)} mean {np.mean(times):.3f}s/img wall {time.time() - t_all:.0f}s", flush=True)
if not a.limit:
    out = CACHE / a.task / f"genreal_s{a.strength}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / f"shard{k_}of{n_}.npz",
        src=np.array([i for i, _ in jobs]),
        var=np.array([v for _, v in jobs]),
        im32=np.stack(out_im),
        im128=np.zeros(0),
        sec_per_img=np.array(times),
    )
    save_json(
        dict(
            task=a.task,
            shard=a.shard,
            n=len(jobs),
            k=a.k,
            strength=a.strength,
            seeds=a.seeds,
            mean_sec_per_img=float(np.mean(times)),
        ),
        out / f"shard{k_}of{n_}.json",
    )
