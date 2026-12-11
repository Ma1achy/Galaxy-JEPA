"""Verify the archived originals in a longitudinal synthetic DEV render manifest."""

import argparse
import hashlib
import json
from os import fstat
from pathlib import Path


def verify(manifest: Path, repository: Path) -> tuple[int, list[str]]:
    data = json.loads(manifest.read_text())
    if not isinstance(data, dict) or data.get("version") != 1 or data.get("cohort") != "longitudinal synthetic DEV":
        raise ValueError("Expected a version 1 longitudinal synthetic DEV manifest.")
    images = data["images"]
    if not isinstance(images, list) or not images or not all(isinstance(row, dict) for row in images):
        raise ValueError("Expected a nonempty list of archived renders.")
    if len({row["id"] for row in images}) != len(images):
        raise ValueError("Expected a nonempty set of unique render IDs.")

    archive = repository / "datasets/splat_realism_bench/longitudinal"
    if archive.resolve() != archive:
        raise ValueError("Expected the longitudinal archive in the repository workspace.")
    seen = set()
    failures = []
    for row in images:
        try:
            image = (repository / row["available_original"]).resolve()
        except RuntimeError:
            failures.append(f"{row['id']}: could not resolve the archived path")
            continue
        if not image.is_relative_to(archive):
            failures.append(f"{row['id']}: path is outside the longitudinal archive")
            continue
        if image in seen:
            failures.append(f"{row['id']}: shares an archived path with another render")
            continue
        seen.add(image)
        if not image.is_file():
            failures.append(f"{row['id']}: archived file is missing or not a regular file")
            continue
        try:
            with image.open("rb") as source:
                byte_count = fstat(source.fileno()).st_size
                digest = hashlib.file_digest(source, "sha256").hexdigest()
        except OSError as error:
            failures.append(f"{row['id']}: {error.strerror}")
            continue
        if byte_count != row["bytes"]:
            failures.append(f"{row['id']}: expected {row['bytes']} bytes, found {byte_count}")
        if digest != row["sha256"]:
            failures.append(f"{row['id']}: expected SHA-256 {row['sha256']}, found {digest}")
    return len(images), failures


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest",
        type=Path,
        nargs="?",
        default=repository / "docs/research/benchmarks/rosse-user-2026-12-11.json",
    )
    args = parser.parse_args()
    try:
        count, failures = verify(args.manifest, repository)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Unable to verify the baseline manifest: {error}\n")
    if failures:
        parser.exit(1, "\n".join(failures) + "\n")
    print(f"Verified size and SHA-256 for all {count} archived originals.")


if __name__ == "__main__":
    main()
