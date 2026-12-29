import os
import ast
import pickle
import argparse
import numpy as np
import torch
import sys

sys.path.insert(0, "Eval/CFM")

from cfm.inference import CFMRewardInferencer
import json

def load_prompts(prompt_file):
    """
    从 pkl 文件加载 prompt。
    pkl 是一个 list，每个元素为 dict：
        {'question_id': '000000000139.jpg',
         'prompt': "['caption1', 'caption2', ...]"}
    其中 prompt 字段是 caption 列表的字符串形式，默认取第一个 caption。
    """
    with open(prompt_file, "rb") as f:
        data = pickle.load(f)

    prompts = []
    for item in data:
        prompt = item["prompt"]
        # prompt 可能是字符串形式的列表，解析后取第一个 caption
        if isinstance(prompt, str):
            try:
                parsed = ast.literal_eval(prompt)
                if isinstance(parsed, (list, tuple)) and len(parsed) > 0:
                    prompt = parsed[0]
                else:
                    prompt = str(parsed)
            except (ValueError, SyntaxError):
                pass
        elif isinstance(prompt, (list, tuple)) and len(prompt) > 0:
            prompt = prompt[0]
        prompts.append(prompt)
    return prompts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--prompt_file", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--output", type=str, default=None,
                        help="结果保存路径（.json）。若不指定则不保存。")
    args = parser.parse_args()

    image_names = sorted([
        x for x in os.listdir(args.image_dir)
        if x.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
    ])

    image_paths = [
        os.path.join(args.image_dir, x)
        for x in image_names
    ]

    prompts = load_prompts(args.prompt_file)

    assert len(image_paths) == len(prompts), \
        f"{len(image_paths)} images vs {len(prompts)} prompts"

    scorer = CFMRewardInferencer(
        checkpoint_path=args.checkpoint,
        device="cuda"
    )

    all_scores = []

    for i in range(0, len(image_paths), args.batch_size):
        batch_images = image_paths[i:i + args.batch_size]
        batch_prompts = prompts[i:i + args.batch_size]

        with torch.inference_mode():
            scores = scorer.reward(
                prompts=batch_prompts,
                image_paths=batch_images
            )

        scores = scores.detach().float().cpu().numpy().reshape(-1)
        all_scores.extend(scores.tolist())

        print(
            f"[{min(i + args.batch_size, len(image_paths))}/{len(image_paths)}] "
            f"mean={np.mean(all_scores):.4f}"
        )

    all_scores = np.asarray(all_scores)

    print("=" * 60)
    print(f"Images : {len(all_scores)}")
    print(f"CFM mean: {all_scores.mean():.6f}")
    print(f"CFM std : {all_scores.std():.6f}")
    print("=" * 60)

    if args.output:
        out_dir = os.path.dirname(os.path.abspath(args.output))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        result = {
            "num_images": int(len(all_scores)),
            "cfm_mean": float(all_scores.mean()),
            "cfm_std": float(all_scores.std()),
            "per_image": [
                {
                    "image": image_names[idx],
                    "prompt": prompts[idx],
                    "score": float(all_scores[idx]),
                }
                for idx in range(len(all_scores))
            ],
        }

        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        print(f"Saved results to: {args.output}")

if __name__ == "__main__":
    main()
