import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
ENV_JSON = ROOT / "environment_versions.json"

TURBO_REQUIRED = [
    "model_index.json",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest():
    if not ENV_JSON.exists():
        raise FileNotFoundError(f"Missing {ENV_JSON}")
    meta = json.loads(ENV_JSON.read_text(encoding="utf-8"))
    files = meta.get("files")
    if not isinstance(files, dict) or not files:
        raise RuntimeError(f"Invalid 'files' mapping in {ENV_JSON}")
    clip_rels = sorted(k[len("models/clip-b16/"):] for k in files if k.startswith("models/clip-b16/"))
    sd15_rels = sorted(k[len("models/sd15/"):] for k in files if k.startswith("models/sd15/"))
    timm_entries = []
    for k, info in sorted(files.items()):
        if k.startswith("timm/") and "@" in k:
            repo_part, rev = k.split("@", 1)
            model_name = repo_part.split("/", 1)[1]
            timm_entries.append((model_name, rev, info))
    if len(clip_rels) != 8 or len(sd15_rels) != 13 or "feature_extractor/preprocessor_config.json" not in sd15_rels:
        raise RuntimeError("Unexpected model file list in environment_versions.json")
    if len(timm_entries) != 2:
        raise RuntimeError("Unexpected timm entries in environment_versions.json")
    return files, clip_rels, sd15_rels, timm_entries


def hf_hub_cache_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    if os.environ.get("XDG_CACHE_HOME"):
        return Path(os.environ["XDG_CACHE_HOME"]) / "huggingface" / "hub"
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        return Path(HF_HUB_CACHE)
    except Exception:
        return Path.home() / ".cache" / "huggingface" / "hub"


def verify_recorded_checksums(root_dir: Path = ROOT, check_timm: bool = True, check_turbo: bool = True):
    files, _, _, timm_entries = load_manifest()
    model_items = [(rel, info) for rel, info in sorted(files.items()) if rel.startswith("models/")]
    if len(model_items) != 21:
        raise RuntimeError(f"Expected 21 models/* checksum entries, found {len(model_items)}")
    errors = []
    checked = 0
    recorded_set = {rel for rel, _ in model_items}
    for rel, info in model_items:
        fp = root_dir / rel
        if not fp.is_file():
            errors.append(f"{rel}: missing")
            continue
        sz = fp.stat().st_size
        got = sha256_file(fp)
        checked += 1
        if sz != int(info["bytes"]) or got != info["sha256"]:
            errors.append(f"{rel}: got ({sz}, {got}), expected ({info['bytes']}, {info['sha256']})")
    for msub in ("models/clip-b16", "models/sd15"):
        mdir = root_dir / msub
        if mdir.is_dir():
            for extra_fp in sorted(mdir.rglob("*")):
                if not extra_fp.is_file():
                    continue
                if ".cache" in extra_fp.parts or any(pt.startswith(".") for pt in extra_fp.parts):
                    continue
                if extra_fp.suffix in (".safetensors", ".bin", ".ckpt", ".pt", ".pth", ".onnx"):
                    rel_e = extra_fp.relative_to(root_dir).as_posix()
                    if rel_e not in recorded_set:
                        errors.append(f"{rel_e}: unexpected conflicting weight file present; remove stale weights")
    if check_turbo:
        for rel in TURBO_REQUIRED:
            fp = root_dir / "models/sd-turbo" / rel
            if not fp.is_file() or fp.stat().st_size <= 0:
                errors.append(f"models/sd-turbo/{rel}: missing or empty")
    if check_timm:
        hub = hf_hub_cache_dir()
        for model_name, rev, info in timm_entries:
            fp = hub / f"models--timm--{model_name}" / "snapshots" / rev / "model.safetensors"
            if not fp.is_file():
                errors.append(f"timm/{model_name}@{rev}: missing at {fp}")
                continue
            sz = fp.stat().st_size
            got = sha256_file(fp)
            checked += 1
            if sz != int(info["bytes"]) or got != info["sha256"]:
                errors.append(f"timm/{model_name}@{rev}: got ({sz}, {got}), expected ({info['bytes']}, {info['sha256']})")
    if errors:
        raise RuntimeError("Model verification failed:\n  " + "\n  ".join(errors))
    if checked == 0:
        raise RuntimeError("Zero files were verified against environment_versions.json")
    print(f"Verified {checked} archived checkpoint SHA-256 digests and {len(TURBO_REQUIRED) if check_turbo else 0} SD-Turbo files.", flush=True)
    return checked


def all_present(base: Path, rels) -> bool:
    return all((base / r).is_file() and (base / r).stat().st_size > 0 for r in rels)


def download_all(verify: bool = True):
    from huggingface_hub import snapshot_download
    import timm

    _, clip_rels, sd15_rels, timm_entries = load_manifest()
    MODELS.mkdir(parents=True, exist_ok=True)

    clip_dir = MODELS / "clip-b16"
    if not all_present(clip_dir, clip_rels):
        snapshot_download(
            repo_id="openai/clip-vit-base-patch16",
            local_dir=str(clip_dir),
            allow_patterns=clip_rels,
        )
        print("Saved", clip_dir, flush=True)
    if not all_present(clip_dir, clip_rels):
        raise RuntimeError(f"Incomplete download in {clip_dir}")

    sd15_dir = MODELS / "sd15"
    if not all_present(sd15_dir, sd15_rels):
        snapshot_download(
            repo_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
            local_dir=str(sd15_dir),
            allow_patterns=sd15_rels,
        )
        print("Saved", sd15_dir, flush=True)
    if not all_present(sd15_dir, sd15_rels):
        raise RuntimeError(f"Incomplete download in {sd15_dir}")

    turbo_dir = MODELS / "sd-turbo"
    if not all_present(turbo_dir, TURBO_REQUIRED):
        snapshot_download(
            repo_id="stabilityai/sd-turbo",
            local_dir=str(turbo_dir),
            allow_patterns=TURBO_REQUIRED,
        )
        print("Saved", turbo_dir, flush=True)
    if not all_present(turbo_dir, TURBO_REQUIRED):
        raise RuntimeError(f"Incomplete download in {turbo_dir}")

    for model_name, rev, _ in timm_entries:
        snapshot_download(
            repo_id=f"timm/{model_name}",
            revision=rev,
            allow_patterns=["model.safetensors", "*.json"],
        )
    timm.create_model("resnet50", pretrained=True, num_classes=0)
    timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224)
    if verify:
        verify_recorded_checksums()
    print("All models ready.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-checksums", action="store_true", default=True)
    ap.add_argument("--no-verify-checksums", action="store_false", dest="verify_checksums")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    if args.verify_only:
        verify_recorded_checksums()
    else:
        download_all(verify=args.verify_checksums)
