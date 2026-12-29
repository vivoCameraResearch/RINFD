#!/usr/bin/env python3

import argparse
import gc
import json
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file


INDEX_NAME = "diffusion_pytorch_model.safetensors.index.json"
SINGLE_WEIGHT_NAME = "diffusion_pytorch_model.safetensors"


def is_guidance_key(key: str) -> bool:
    """只匹配名称中独立的 guidance_embedder 模块。"""
    return "guidance_embedder" in key.split(".")


def get_safetensors_metadata(path: Path):
    with safe_open(path, framework="pt", device="cpu") as f:
        return f.metadata()


def ensure_destination(src: Path, dst: Path, overwrite: bool):
    if src.resolve() == dst.resolve():
        raise ValueError("源目录和目标目录不能相同。")

    dst.mkdir(parents=True, exist_ok=True)

    existing_weights = list(dst.glob("*.safetensors"))
    existing_index = dst / INDEX_NAME

    if (existing_weights or existing_index.exists()) and not overwrite:
        raise FileExistsError(
            f"目标目录已包含权重文件：{dst}\n"
            "请使用一个空目录，或显式传入 --overwrite。"
        )


def convert_one_shard(
    src_path: Path,
    dst_path: Path,
):
    print(f"[Convert] {src_path.name}")

    metadata = get_safetensors_metadata(src_path)
    state_dict = load_file(src_path, device="cpu")

    filtered_state_dict = {}
    removed_keys = []

    for key, tensor in state_dict.items():
        if is_guidance_key(key):
            removed_keys.append(key)
        else:
            filtered_state_dict[key] = tensor

    # metadata 可能为空；save_file 接受 None 或 Dict[str, str]
    save_file(
        filtered_state_dict,
        dst_path,
        metadata=metadata,
    )

    kept_info = {
        key: tensor.numel() * tensor.element_size()
        for key, tensor in filtered_state_dict.items()
    }

    del state_dict
    del filtered_state_dict
    gc.collect()

    return kept_info, removed_keys


def convert_sharded_checkpoint(src: Path, dst: Path):
    index_path = src / INDEX_NAME

    with index_path.open("r", encoding="utf-8") as f:
        old_index = json.load(f)

    if "weight_map" not in old_index:
        raise KeyError(f"{index_path} 中不存在 weight_map。")

    old_weight_map = old_index["weight_map"]
    shard_names = sorted(set(old_weight_map.values()))

    print(f"[Info] 检测到分片 checkpoint，共 {len(shard_names)} 个 shard。")

    new_weight_map = {}
    total_size = 0
    all_removed_keys = []

    for shard_name in shard_names:
        src_shard = src / shard_name
        dst_shard = dst / shard_name

        if not src_shard.exists():
            raise FileNotFoundError(f"缺少权重分片：{src_shard}")

        kept_info, removed_keys = convert_one_shard(
            src_shard,
            dst_shard,
        )

        for key, size in kept_info.items():
            new_weight_map[key] = shard_name
            total_size += size

        all_removed_keys.extend(removed_keys)

    new_metadata = dict(old_index.get("metadata", {}))
    new_metadata["total_size"] = total_size

    new_index = {
        "metadata": new_metadata,
        "weight_map": new_weight_map,
    }

    with (dst / INDEX_NAME).open("w", encoding="utf-8") as f:
        json.dump(new_index, f, indent=2, ensure_ascii=False)

    return all_removed_keys


def convert_single_checkpoint(src: Path, dst: Path):
    src_weight = src / SINGLE_WEIGHT_NAME
    dst_weight = dst / SINGLE_WEIGHT_NAME

    print("[Info] 检测到单文件 checkpoint。")

    _, removed_keys = convert_one_shard(
        src_weight,
        dst_weight,
    )

    return removed_keys


def convert_config(src: Path, dst: Path):
    src_config = src / "config.json"

    if not src_config.exists():
        raise FileNotFoundError(f"找不到配置文件：{src_config}")

    with src_config.open("r", encoding="utf-8") as f:
        config = json.load(f)

    old_value = config.get("guidance_embeds", None)
    config["guidance_embeds"] = False

    with (dst / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(
        f"[Config] guidance_embeds: {old_value!r} -> False"
    )


def copy_non_weight_files(src: Path, dst: Path):
    """
    复制 transformer 目录下除权重、index 和 config 外的其他普通文件。
    通常 FLUX transformer 目录不需要额外文件，但这里一并保留。
    """
    excluded = {
        INDEX_NAME,
        SINGLE_WEIGHT_NAME,
        "config.json",
    }

    for path in src.iterdir():
        if not path.is_file():
            continue
        if path.name in excluded:
            continue
        if path.suffix == ".safetensors":
            continue

        shutil.copy2(path, dst / path.name)


def verify_checkpoint(dst: Path):
    config_path = dst / "config.json"

    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    if config.get("guidance_embeds") is not False:
        raise RuntimeError("输出 config.json 的 guidance_embeds 不是 false。")

    index_path = dst / INDEX_NAME

    if index_path.exists():
        with index_path.open("r", encoding="utf-8") as f:
            index = json.load(f)

        bad_index_keys = [
            key for key in index["weight_map"]
            if is_guidance_key(key)
        ]

        if bad_index_keys:
            raise RuntimeError(
                "输出 index 中仍存在 guidance_embedder：\n"
                + "\n".join(bad_index_keys)
            )

        shard_names = sorted(set(index["weight_map"].values()))
    else:
        shard_names = [SINGLE_WEIGHT_NAME]

    bad_weight_keys = []

    for shard_name in shard_names:
        shard_path = dst / shard_name

        with safe_open(
            shard_path,
            framework="pt",
            device="cpu",
        ) as f:
            for key in f.keys():
                if is_guidance_key(key):
                    bad_weight_keys.append(
                        f"{shard_name}: {key}"
                    )

    if bad_weight_keys:
        raise RuntimeError(
            "输出权重中仍存在 guidance_embedder：\n"
            + "\n".join(bad_weight_keys)
        )

    print("[Verify] checkpoint 验证通过。")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "将 FLUX transformer checkpoint 转换为 "
            "guidance_embeds=False 的 checkpoint。"
        )
    )

    parser.add_argument(
        "--src",
        type=Path,
        required=True,
        help="原始 FLUX.1-dev 的 transformer 目录",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        required=True,
        help="输出 no-guidance transformer 目录",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="允许覆盖目标目录中已有的同名权重文件",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    src = args.src.expanduser().resolve()
    dst = args.dst.expanduser().resolve()

    if not src.is_dir():
        raise NotADirectoryError(f"源目录不存在：{src}")

    ensure_destination(src, dst, args.overwrite)

    index_path = src / INDEX_NAME
    single_weight_path = src / SINGLE_WEIGHT_NAME

    if index_path.exists():
        removed_keys = convert_sharded_checkpoint(src, dst)
    elif single_weight_path.exists():
        removed_keys = convert_single_checkpoint(src, dst)
    else:
        raise FileNotFoundError(
            "没有找到 FLUX safetensors checkpoint：\n"
            f"  {index_path}\n"
            f"  {single_weight_path}"
        )

    convert_config(src, dst)
    copy_non_weight_files(src, dst)
    verify_checkpoint(dst)

    print("\n[Removed guidance parameters]")
    for key in sorted(removed_keys):
        print(f"  - {key}")

    if not removed_keys:
        print("  没有发现 guidance_embedder 参数。")
        print("  请确认输入是否为原始 FLUX.1-dev checkpoint。")

    print(f"\n[Done] 输出目录：{dst}")


if __name__ == "__main__":
    main()