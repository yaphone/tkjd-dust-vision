"""Validate YOLO dataset integrity (image/label pairing and annotation format)."""

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SPLITS = ("train", "val", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
NUM_CLASSES = 1


def check_split(split: str) -> dict:
    img_dir = DATA_DIR / "images" / split
    lbl_dir = DATA_DIR / "labels" / split

    images = {p.stem: p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
    labels = {p.stem: p for p in lbl_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"}

    missing_labels = sorted(set(images) - set(labels))
    orphan_labels = sorted(set(labels) - set(images))

    empty_labels = 0
    total_boxes = 0
    bad_lines = []

    for stem, lbl_path in labels.items():
        text = lbl_path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            empty_labels += 1
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            parts = line.split()
            if len(parts) != 5:
                bad_lines.append((lbl_path.name, lineno, f"expected 5 fields, got {len(parts)}"))
                continue
            try:
                cls_id = int(parts[0])
                x, y, w, h = (float(v) for v in parts[1:])
            except ValueError:
                bad_lines.append((lbl_path.name, lineno, "non-numeric value"))
                continue

            if not (0 <= cls_id < NUM_CLASSES):
                bad_lines.append((lbl_path.name, lineno, f"class id {cls_id} out of range"))
            elif not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                bad_lines.append((lbl_path.name, lineno, f"bbox out of [0,1]: {x},{y},{w},{h}"))
            else:
                total_boxes += 1

    return {
        "split": split,
        "images": len(images),
        "labels": len(labels),
        "missing_labels": missing_labels,
        "orphan_labels": orphan_labels,
        "empty_labels": empty_labels,
        "total_boxes": total_boxes,
        "bad_lines": bad_lines,
    }


def main() -> None:
    has_error = False
    for split in SPLITS:
        res = check_split(split)
        avg_boxes = res["total_boxes"] / max(res["images"], 1)
        print(
            f"[{split:5s}] images={res['images']}, labels={res['labels']}, "
            f"boxes={res['total_boxes']} (avg {avg_boxes:.2f}/img), "
            f"empty_labels={res['empty_labels']}, "
            f"missing_labels={len(res['missing_labels'])}, "
            f"orphan_labels={len(res['orphan_labels'])}, "
            f"bad_lines={len(res['bad_lines'])}"
        )
        if res["missing_labels"] or res["orphan_labels"] or res["bad_lines"]:
            has_error = True
            for item in res["bad_lines"][:10]:
                print("  BAD:", item)

    if has_error:
        raise SystemExit(1)
    print("Dataset check passed with no errors.")


if __name__ == "__main__":
    main()
