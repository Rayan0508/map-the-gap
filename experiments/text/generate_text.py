import sys
from pathlib import Path
import numpy as np
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from common import CACHE, class_names

pipe = StableDiffusionPipeline.from_pretrained(
    ROOT / "models/sd-turbo",
    torch_dtype=torch.float16,
    variant="fp16",
    local_files_only=True,
).to("cuda")
pipe.set_progress_bar_config(disable=True)

for task in ["pets", "dtd"]:
    names, template = class_names(task)
    n = len(names) * 50
    classes = np.tile(np.repeat(np.arange(len(names)), 50), 2)
    seeds = np.arange(2 * n) + (4100000 if task == "pets" else 5100000)
    pool = np.repeat([0, 1], n)
    out = []
    for i in range(0, 2 * n, 12):
        prompts = [template.format(names[c]) for c in classes[i : i + 12]]
        gens = [torch.Generator("cuda").manual_seed(int(seed)) for seed in seeds[i : i + 12]]
        images = pipe(
            prompt=prompts,
            generator=gens,
            num_inference_steps=1,
            guidance_scale=0.0,
            height=512,
            width=512,
        ).images
        out.extend([np.asarray(x.resize((224, 224), Image.Resampling.BICUBIC)) for x in images])
        if i % 240 == 0:
            print(task, i, flush=True)
    arr = np.stack(out)
    assert len(arr) == 2 * n
    dest = CACHE / task / "gen_text"
    dest.mkdir(parents=True, exist_ok=True)
    np.savez(dest / "all.npz", im32=arr, cls=classes, var=pool, noise_seed=seeds)
    print(task, arr.shape, flush=True)
