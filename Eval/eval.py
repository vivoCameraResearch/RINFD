
"""
Evaluation entry point.

Reads images from ``--distilled_dir`` and matching prompts from
``--captions_dir``, runs the requested metrics, then writes the **mean**
of every metric into a single JSON file at ``--output_json``.

Metrics:
  - FID        : Frechet Inception Distance (distilled set vs --ref_dir)
  - Patch-FID  : FID on 299x299 center-cropped patches
  - CLIPScore  : mean cosine similarity (image, text) via OpenAI CLIP
  - ImageReward: mean ImageReward-v1.0 score
  - HPSv2      : mean Human Preference Score v2
  - PickScore  : mean PickScore (image-text similarity logit)

Usage example
-------------
python eval.py \\
    --distilled_dir /path/to/generated_imgs \\
    --ref_dir       /path/to/reference_imgs \\
    --captions_dir  /path/to/captions.txt   \\
    --total_eval_samples 5000               \\
    --output_json   ./eval_result.json
"""

import argparse
import json
import os
import pickle

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from coco_evaluator import evaluate_model


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

_IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def _list_images(distilled_dir):
    files = sorted(
        f for f in os.listdir(distilled_dir)
        if f.lower().endswith(_IMG_EXTS)
    )
    return [os.path.join(distilled_dir, f) for f in files]


def _load_captions(captions_path):
    """Load captions from a .txt / .pkl file or a directory containing one."""
    if os.path.isdir(captions_path):
        candidates = ["captions.pkl", "prompts.pkl",
                      "captions.txt", "prompts.txt"]
        for c in candidates:
            p = os.path.join(captions_path, c)
            if os.path.isfile(p):
                captions_path = p
                break
        else:
            raise FileNotFoundError(
                f"No captions file found in '{captions_path}'. "
                f"Expected one of: {candidates}"
            )

    ext = os.path.splitext(captions_path)[1].lower()
    if ext == ".pkl":
        with open(captions_path, "rb") as f:
            data = pickle.load(f)
        out = []
        for i, item in enumerate(data):
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict):
                key = next((k for k in ("prompt", "caption") if k in item), None)
                if key is None:
                    raise KeyError(
                        f"Caption #{i}: dict has no 'prompt'/'caption' key."
                    )
                out.append(item[key])
            else:
                raise TypeError(f"Caption #{i}: unexpected type {type(item)}.")
        return out
    else:
        with open(captions_path, "r", encoding="utf-8") as f:
            return [line.rstrip("\n") for line in f if line.strip()]


def load_data(distilled_dir, captions_path, total_eval_samples):
    """Return (all_images: list[np.uint8 HxWx3], all_captions: list[str])."""
    img_paths = _list_images(distilled_dir)
    captions = _load_captions(captions_path)

    n = min(len(img_paths), len(captions))
    if len(img_paths) != len(captions):
        print(f"[eval] WARNING: #images ({len(img_paths)}) != "
              f"#captions ({len(captions)}); using first {n}.")
    if total_eval_samples and total_eval_samples > 0:
        n = min(n, total_eval_samples)

    all_images = []
    for p in tqdm(img_paths[:n], desc="loading images"):
        all_images.append(np.array(Image.open(p).convert("RGB"), dtype=np.uint8))

    print(f"[eval] loaded {n} pairs from '{distilled_dir}'.")
    return all_images, captions[:n]


# ---------------------------------------------------------------------------
# Metric implementations
# ---------------------------------------------------------------------------

@torch.no_grad()
def mean_clip_score(images, captions, clip_model="ViT-B/32",
                    device="cuda", batch_size=64):
    """Mean CLIPScore using HuggingFace CLIPModel.

    Follows the common convention (e.g. CleanFID / DMD2) of prepending
    ``"A photo depicts "`` to every caption before encoding.
    """
    from coco_evaluator import CenterCropLongEdge
    from transformers import CLIPModel, CLIPProcessor

    # Load local weights only once (avoid re-loading inside the batch loop).
    clip_model_path = "/path/to/utils/clip-ViT-B-32/0_CLIPModel"
    clip_m = CLIPModel.from_pretrained(clip_model_path).to(device).eval()
    processor = CLIPProcessor.from_pretrained(clip_model_path)
    image_processor = processor.image_processor
    tokenizer = processor.tokenizer
    crop = CenterCropLongEdge()

    def preprocess(image_np, resize=256):
        pil = crop(Image.fromarray(image_np))
        results = image_processor(pil.resize((resize, resize), Image.LANCZOS))
        return torch.from_numpy(results["pixel_values"][0])

    prefix = "A photo depicts "
    all_sims = []
    for start in tqdm(range(0, len(images), batch_size), desc="CLIPScore"):
        end = min(start + batch_size, len(images))
        imgs = torch.stack([preprocess(images[i]) for i in range(start, end)]).to(device)
        caps = [prefix + c for c in captions[start:end]]

        # Tokenize with the HF CLIP tokenizer (matches the loaded model).
        text_inputs = tokenizer(
            caps,
            padding="max_length",
            truncation=True,
            max_length=77,
            return_tensors="pt",
        ).to(device)

        img_embs = clip_m.get_image_features(pixel_values=imgs)
        txt_embs = clip_m.get_text_features(
            input_ids=text_inputs["input_ids"],
            attention_mask=text_inputs["attention_mask"],
        )
        sims = torch.nn.functional.cosine_similarity(img_embs, txt_embs, dim=1)
        all_sims.append(sims.float().cpu())

    return float(torch.cat(all_sims).mean().item())


@torch.no_grad()
def mean_image_reward(images, captions, device):
    import ImageReward as RM
    # model = RM.load("ImageReward-v1.0", device=device)
    model = RM.load("ImageReward-v1.0", device=device)
    scores = [
        model.score(prompt, Image.fromarray(img))
        for img, prompt in tqdm(zip(images, captions), total=len(images),
                                desc="ImageReward")
    ]
    return float(np.mean(scores))


@torch.no_grad()
def mean_hpsv2(images, captions, hps_version="v2"):
    import hpsv2
    scores = []
    for img, prompt in tqdm(zip(images, captions), total=len(images),
                            desc="HPSv2"):
        s = hpsv2.score(Image.fromarray(img), prompt, hps_version=hps_version)
        scores.append(float(s[0]) if isinstance(s, (list, tuple, np.ndarray)) else float(s))
    return float(np.mean(scores))


@torch.no_grad()
def mean_pickscore(images, captions, device):
    from transformers import AutoProcessor, AutoModel

    proc = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
    model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").eval().to(device)

    # proc = AutoProcessor.from_pretrained("path_to_utils/CLIP-ViT-H-14-laion2B-s32B-b79K")
    # model = AutoModel.from_pretrained("path_to_utils/PickScore_v1").eval().to(device)

    scores = []
    for img, prompt in tqdm(zip(images, captions), total=len(images),
                            desc="PickScore"):
        img_inp = proc(images=Image.fromarray(img), return_tensors="pt",
                       padding=True, truncation=True, max_length=77).to(device)
        txt_inp = proc(text=prompt, return_tensors="pt",
                       padding=True, truncation=True, max_length=77).to(device)
        img_emb = model.get_image_features(**img_inp)
        img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
        txt_emb = model.get_text_features(**txt_inp)
        txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)
        scores.append(float((model.logit_scale.exp() * (txt_emb @ img_emb.T)).item()))
    return float(np.mean(scores))


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def _strtobool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1"):
        return True
    if v.lower() in ("no", "false", "f", "0"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean expected, got '{v}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate_model", type=_strtobool, default=False,
                        help="Compute FID and Patch-FID.")
    parser.add_argument("--clip_score", type=_strtobool, default=True,
                        help="Compute mean CLIPScore.")
    parser.add_argument("--compute_image_reward", type=_strtobool, default=True,
                        help="Compute mean ImageReward.")
    parser.add_argument("--hpsv2", type=_strtobool, default=True,
                        help="Compute mean HPSv2.")
    parser.add_argument("--PickScore", type=_strtobool, default=True,
                        help="Compute mean PickScore.")
    parser.add_argument("--eval_res", type=int, default=None,
                        help="Resize resolution for FID (None = no resize).")
    parser.add_argument("--ref_dir", type=str, default="/path/to/Results/origin_img/flux",   # ./origin_imgs
                        help="Reference image directory (for FID).")
    parser.add_argument("--distilled_dir", type=str, default="/path/to/Results/origin_img/flux",    # ./distilled_imgs_dir
                        help="Generated image directory to evaluate.")
    parser.add_argument("--captions_dir", type=str, default="/path/to/datasets/coco2017/prompts.pkl", # ./captions_dir
                        help="Captions file (.txt/.pkl) or directory containing one.")
    parser.add_argument("--total_eval_samples", type=int, default=5000,  # 5000
                        help="Max number of (image, caption) pairs to evaluate.")
    parser.add_argument("--output_json", type=str, default="/path/to/Results/eval_result_flux.json",   # ./eval_results.json
                        help="Path to write the JSON results file.")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--clip_model", type=str, default="ViT-B/32",
                        choices=["ViT-B/32", "ViT-G/14"])
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    all_images, all_captions = load_data(
        args.distilled_dir, args.captions_dir, args.total_eval_samples
    )

    # ------------------------------------------------------------------
    # 2. Compute metrics
    # ------------------------------------------------------------------
    results = {"n_samples": len(all_images)}

    if args.evaluate_model:
        print("[eval] Computing FID ...")
        results["fid"] = float(evaluate_model(args, args.device, all_images, patch_fid=False))
        print("FID:", results["fid"])
        print("[eval] Computing Patch-FID ...")
        results["patch_fid"] = float(evaluate_model(args, args.device, all_images, patch_fid=True))
        print("Patch FID:", results["patch_fid"])

    if args.clip_score:
        results["clip_score"] = mean_clip_score(
            all_images, all_captions, clip_model=args.clip_model, device=args.device
        )
        print("CLIP Score:", results["clip_score"])

    if args.compute_image_reward:
        results["image_reward"] = mean_image_reward(
            all_images, all_captions, device=args.device
        )
        print("Image Reward:", results["image_reward"])
        
    if args.hpsv2:
        results["hpsv2"] = mean_hpsv2(all_images, all_captions)
        print("HPSv2:", results["hpsv2"])

    if args.PickScore:
        results["pick_score"] = mean_pickscore(
            all_images, all_captions, device=args.device
        )
        print("Pick Score:", results["pick_score"])

    # ------------------------------------------------------------------
    # 3. Write JSON
    # ------------------------------------------------------------------
    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # 4. Console summary
    # ------------------------------------------------------------------
    print("\n========== Eval Results ==========")
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k:>20s} : {v:.4f}")
        else:
            print(f"  {k:>20s} : {v}")
    print(f"\n  Results saved to: {args.output_json}")
    print("==================================")
