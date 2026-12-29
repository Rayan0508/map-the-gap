import sys
import numpy as np, torch, torch.nn.functional as Fnn
from transformers import CLIPModel, CLIPTokenizer
from common import ROOT, CACHE, splits, load_data, class_names

dev = "cuda"
clip = CLIPModel.from_pretrained(ROOT / "models/clip-b16", torch_dtype=torch.float16).to(dev).eval()
tok = CLIPTokenizer.from_pretrained(ROOT / "models/clip-b16")
mean = torch.tensor([0.4815, 0.4578, 0.4082], device=dev).view(1, 3, 1, 1).half()
std = torch.tensor([0.2686, 0.2613, 0.2758], device=dev).view(1, 3, 1, 1).half()
for task in sys.argv[1:]:
    sp, _ = splits(task)
    xtr = load_data(task)[0]
    names, template = class_names(task)
    with torch.no_grad():
        t = tok([template.format(n) for n in names], padding=True, return_tensors="pt").to(dev)
        tf = Fnn.normalize(clip.text_projection(clip.text_model(**t).pooler_output).float(), dim=-1)

        def run(idx):
            out = []
            for b in range(0, len(idx), 500):
                x = torch.from_numpy(xtr[idx[b : b + 500]]).to(dev).permute(0, 3, 1, 2).half() / 255
                x = Fnn.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
                f = Fnn.normalize(
                    clip.visual_projection(
                        clip.vision_model(pixel_values=(x - mean) / std).pooler_output
                    ).float(),
                    dim=-1,
                )
                out.append(torch.softmax(100 * f @ tf.T, 1).cpu().numpy())
            return np.concatenate(out)

        out = [run(sp["aux"])]
        np.save(CACHE / task / "clip_zs_pool.npy", run(sp["pool"]))
    (CACHE / task).mkdir(parents=True, exist_ok=True)
    np.save(CACHE / task / "clip_zs_aux.npy", np.concatenate(out))
    _, lab = splits(task)
    p = np.concatenate(out)
    print(task, "zero-shot acc on sources", (p.argmax(1) == lab["aux"]).mean())
