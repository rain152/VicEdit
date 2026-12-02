"""Read-only preflight for the published three-modality ICL manifest and media."""

import argparse
import json
from pathlib import Path


FIELDS = {
    "icl_single": ("src_video", "tgt_video", "icl_image_path"),
    "icl_pairs": ("original_video", "video", "icl_src_image_path", "icl_tgt_image_path"),
    "openve_icl": ("src_video", "tgt_video", "icl_src_video_path", "icl_tgt_video_path"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    with args.metadata.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    paths = set()
    for modality, fields in FIELDS.items():
        records = manifest.get(modality, [])
        if not records:
            raise ValueError(f"Missing or empty reference modality: {modality}")
        print(f"{modality}: {len(records):,} records")
        for record in records:
            for field in fields:
                value = record.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{modality}: missing media field {field}")
                path = Path(value)
                paths.add(path if path.is_absolute() else args.data_root / path)
    missing = []
    for path in sorted(paths):
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(path)
    print(f"Media: {len(paths) - len(missing):,}/{len(paths):,} non-empty files present")
    for path in missing[:10]:
        print(f"  missing: {path}")
    if missing:
        print("Media preflight failed; no training should be started. This check does not download data.")
    return int(bool(missing))


if __name__ == "__main__":
    raise SystemExit(main())
