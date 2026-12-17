"""
Step 1 — Download HuggingFace Transformer Weights & Upload to Amazon S3
========================================================================
Best-practice MLOps pattern: NEVER bake multi-hundred-MB or multi-GB Transformer
weights into your Docker image. Instead, store model artifacts in Amazon S3 (or
HuggingFace Hub) and sync them at Pod startup via a Kubernetes InitContainer or
shared CSI/EFS volume.

Usage:
  1. Download locally for laptop testing (saved to ./local_model/flan-t5-small):
     python download_and_upload_model.py

  2. Download AND sync directly to your Amazon S3 bucket:
     python download_and_upload_model.py --s3-bucket <YOUR-S3-BUCKET>

  3. Swap to a larger Transformer / LLM anytime:
     python download_and_upload_model.py --model-id google/flan-t5-base --s3-bucket <YOUR-S3-BUCKET>
"""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def download_model(model_id: str, local_dir: Path) -> Path:
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[1/2] Downloading '{model_id}' from HuggingFace Hub -> {local_dir} ...")
    snapshot_download(
        repo_id=model_id,
        local_dir=str(local_dir),
        ignore_patterns=["*.h5", "*.ot", "*.msgpack", "flax_model*", "tf_model*"],
    )
    total_mb = sum(p.stat().st_size for p in local_dir.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"[SAVED ✓] {local_dir} ({total_mb:.1f} MB)")
    return local_dir


def upload_dir_to_s3(local_dir: Path, bucket: str, s3_prefix: str) -> None:
    import boto3

    s3 = boto3.client("s3")
    files = [p for p in local_dir.rglob("*") if p.is_file()]
    print(f"[2/2] Uploading {len(files)} artifact files -> s3://{bucket}/{s3_prefix}/ ...")
    for file_path in files:
        rel_key = file_path.relative_to(local_dir).as_posix()
        s3_key = f"{s3_prefix.rstrip('/')}/{rel_key}"
        s3.upload_file(str(file_path), bucket, s3_key)
        print(f"  uploaded -> s3://{bucket}/{s3_key}")
    print(f"[UPLOADED TO S3 ✓] s3://{bucket}/{s3_prefix}/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a HuggingFace Transformer and optionally upload it to S3.")
    parser.add_argument("--model-id", default="google/flan-t5-small", help="HuggingFace repo ID")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "local_model" / "flan-t5-small")
    parser.add_argument("--s3-bucket", type=str, default=None, help="Target Amazon S3 bucket name")
    parser.add_argument("--s3-prefix", type=str, default="models/flan-t5-small", help="Target S3 key prefix")
    args = parser.parse_args()

    saved_dir = download_model(args.model_id, args.out_dir)
    if args.s3_bucket:
        upload_dir_to_s3(saved_dir, args.s3_bucket, args.s3_prefix)


if __name__ == "__main__":
    main()
