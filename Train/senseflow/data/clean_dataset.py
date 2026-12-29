"""
Clean LAION dataset JSON by validating images.

Checks each image for:
  - File exists
  - PIL can open and verify it
  - Not corrupted (can fully decode)
  - Not excessively large (DecompressionBomb protection)

Removes invalid entries from keys/image_paths/prompts in-place,
with a backup of the original file.

Usage:
    python clean_dataset.py [json_path] [--workers N] [--backup]

Example:
    python clean_dataset.py \
        /path/to/dataset_0810.json \
        --workers 32 --backup
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool, cpu_count

from PIL import Image

# Disable PIL's DecompressionBomb check during validation;
# we apply our own size threshold instead.
Image.MAX_IMAGE_PIXELS = None

# Maximum allowed image pixels (width * height). Images larger than
# this are considered unsafe / too costly to decode.
# 50 megapixels ≈ 7071 x 7071, well above normal 1024x1024 training imgs.
MAX_PIXELS = 50_000_000

# Maximum file size in bytes (50 MB). Larger files are suspicious.
MAX_FILE_SIZE = 50 * 1024 * 1024


def check_image(args):
    """Check a single image. Returns (index, ok, reason)."""
    idx, img_path = args
    try:
        if not os.path.isfile(img_path):
            return idx, False, "file_not_found"

        file_size = os.path.getsize(img_path)
        if file_size == 0:
            return idx, False, "empty_file"
        if file_size > MAX_FILE_SIZE:
            return idx, False, f"file_too_large_{file_size}"

        with Image.open(img_path) as img:
            # verify() checks structural integrity without full decode
            img.verify()

        # verify() leaves the file unusable; re-open and fully decode
        # to catch truncated / corrupt files that verify() may miss.
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            w, h = img.size
            if w <= 0 or h <= 0:
                return idx, False, "invalid_dimensions"
            if w * h > MAX_PIXELS:
                return idx, False, f"too_many_pixels_{w}x{h}"
            # Force full decode by accessing pixels
            img.load()

        return idx, True, "ok"
    except Exception as e:
        return idx, False, f"{type(e).__name__}: {e}"


def main():
    parser = argparse.ArgumentParser(
        description="Clean LAION dataset JSON by validating images."
    )
    parser.add_argument(
        "json_path",
        type=str,
        help="Path to dataset JSON file.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, cpu_count() // 2),
        help="Number of parallel workers (default: half of CPU cores).",
    )
    parser.add_argument(
        "--backup",
        action="store_true",
        help="Create a .bak backup of the original JSON before writing.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only report invalid images, do not modify the JSON.",
    )
    args = parser.parse_args()

    json_path = os.path.abspath(args.json_path)
    if not os.path.isfile(json_path):
        print(f"ERROR: JSON file not found: {json_path}")
        sys.exit(1)

    print(f"Loading dataset: {json_path}")
    with open(json_path, "r") as f:
        data = json.load(f)

    keys = data.get("keys", [])
    image_paths = data.get("image_paths", [])
    prompts = data.get("prompts", [])

    n = len(image_paths)
    assert len(keys) == n == len(prompts), (
        f"Inconsistent lengths: keys={len(keys)}, "
        f"image_paths={len(image_paths)}, prompts={len(prompts)}"
    )
    print(f"Total samples: {n}")
    print(f"Workers: {args.workers}")
    print(f"Max pixels: {MAX_PIXELS:,}  |  Max file size: {MAX_FILE_SIZE // (1024*1024)} MB")

    # Build work items
    work_items = list(enumerate(image_paths))

    # Parallel validation
    t0 = time.time()
    invalid_indices = []
    reason_counts = {}
    processed = 0

    with Pool(processes=args.workers) as pool:
        for idx, ok, reason in pool.imap_unordered(check_image, work_items, chunksize=64):
            processed += 1
            if not ok:
                invalid_indices.append(idx)
                reason_key = reason.split(":")[0].split("_")[0]
                reason_counts[reason_key] = reason_counts.get(reason_key, 0) + 1
            if processed % 5000 == 0 or processed == n:
                elapsed = time.time() - t0
                rate = processed / max(elapsed, 1e-6)
                eta = (n - processed) / max(rate, 1e-6)
                print(
                    f"  [{processed}/{n}] "
                    f"invalid so far: {len(invalid_indices)} "
                    f"({rate:.0f} img/s, ETA {eta/60:.1f} min)"
                )

    elapsed = time.time() - t0
    print(f"\nValidation complete in {elapsed/60:.1f} minutes.")
    print(f"Invalid images found: {len(invalid_indices)}")
    if reason_counts:
        print("Reason breakdown:")
        for reason, count in sorted(reason_counts.items(), key=lambda x: -x[1]):
            print(f"  {reason}: {count}")

    if not invalid_indices:
        print("No invalid images. Dataset is clean.")
        return

    if args.dry_run:
        print("\n[DRY RUN] JSON not modified. First 20 invalid samples:")
        for idx in sorted(invalid_indices)[:20]:
            print(f"  [{idx}] {image_paths[idx]}")
        return

    # Remove invalid entries (sort descending so indices stay valid)
    invalid_sorted = sorted(invalid_indices, reverse=True)
    for idx in invalid_sorted:
        keys.pop(idx)
        image_paths.pop(idx)
        prompts.pop(idx)

    print(f"\nAfter cleaning: {len(keys)} samples remaining.")

    # Backup original
    if args.backup:
        backup_path = json_path + ".bak"
        if not os.path.exists(backup_path):
            print(f"Creating backup: {backup_path}")
            os.rename(json_path, backup_path)
        else:
            print(f"Backup already exists: {backup_path} (skipping)")

    # Write cleaned JSON
    print(f"Writing cleaned JSON: {json_path}")
    cleaned = {
        "keys": keys,
        "image_paths": image_paths,
        "prompts": prompts,
    }
    with open(json_path, "w") as f:
        json.dump(cleaned, f)

    print("Done.")


if __name__ == "__main__":
    main()
