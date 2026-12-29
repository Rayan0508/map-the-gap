import argparse, time
import numpy as np, torch
from PIL import Image
from common import ROOT, CACHE, load_data, class_names, splits, save_json

p = argparse.ArgumentParser()
p.add_argument("task")
p.add_argument("--variants", type=int, default=2)
p.add_argument("--shard", default="0/1")
p.add_argument("--strength", type=float, default=0.35)
p.add_argument("--bs", type=int, default=16)
p.add_argument("--var_offset", type=int, default=0)
p.add_argument("--model", default="sd15")
a = p.parse_args()
k, n = map(int, a.shard.split("/"))

from diffusers import StableDiffusionImg2ImgPipeline

pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    ROOT / ("models/sd15" if a.model == "sd15" else "models/sd-turbo"),
    torch_dtype=torch.float16,
    variant="fp16",
    safety_checker=None,
    requires_safety_checker=False,
).to("cuda")
STEPS, GUID = (30, 6.0) if a.model == "sd15" else (6, 0.0)
pipe.set_progress_bar_config(disable=True)

xtr, ytr, _, _ = load_data(a.task)
sp, lab = splits(a.task)
names, template = class_names(a.task)
local = dict(zip(sp["aux"].tolist(), lab["aux"].tolist()))
RES = xtr.shape[1]
jobs = [(int(i), v) for v in range(a.var_offset, a.var_offset + a.variants) for i in sp["aux"]]
jobs = jobs[k::n]
out = (
    CACHE
    / a.task
    / (
        ("gen" if a.model == "sd15" else f"gen_{a.model}")
        + ("" if a.strength == 0.35 else f"_s{a.strength}")
        + (f"_v{a.var_offset}" if a.var_offset else "")
    )
)
out.mkdir(parents=True, exist_ok=True)
done_file = out / f"shard{k}of{n}.npz"
_exp_src = np.array([i for i, _ in jobs])
_exp_var = np.array([v for _, v in jobs])
if done_file.exists():
    with np.load(done_file) as _z:
        if np.array_equal(_z["src"], _exp_src) and np.array_equal(_z["var"], _exp_var):
            print("exists", done_file)
            raise SystemExit

im32, im128, times = [], [], []
t_all = time.time()
for b in range(0, len(jobs), a.bs):
    batch = jobs[b : b + a.bs]
    src = [Image.fromarray(xtr[i]).resize((512, 512), Image.BICUBIC) for i, _ in batch]
    prompts = [template.format(names[local[i]]) for i, _ in batch]
    gens = [torch.Generator("cuda").manual_seed(i * 16 + v) for i, v in batch]
    torch.cuda.synchronize()
    t0 = time.time()
    imgs = pipe(
        prompt=prompts,
        image=src,
        strength=a.strength,
        guidance_scale=GUID,
        num_inference_steps=STEPS,
        generator=gens,
    ).images
    torch.cuda.synchronize()
    dt = time.time() - t0
    times.append(dt / len(batch))
    im32 += [np.asarray(x.resize((RES, RES), Image.BICUBIC)) for x in imgs]
    if RES == 32:
        im128 += [np.asarray(x.resize((128, 128), Image.BICUBIC)) for x in imgs]
    if b // a.bs % 20 == 0:
        print(f"{b+len(batch)}/{len(jobs)} {dt/len(batch):.3f}s/img", flush=True)
np.savez(
    done_file,
    src=np.array([i for i, _ in jobs]),
    var=np.array([v for _, v in jobs]),
    im32=np.stack(im32),
    im128=np.stack(im128) if im128 else np.zeros(0),
    sec_per_img=np.array(times),
)
save_json(
    dict(
        task=a.task,
        shard=a.shard,
        n=len(jobs),
        wall=time.time() - t_all,
        mean_sec_per_img=float(np.mean(times)),
        gpu=torch.cuda.get_device_name(),
    ),
    out / f"shard{k}of{n}.json",
)
print("done", time.time() - t_all)
