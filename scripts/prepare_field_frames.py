"""Clean camera1/camera2 field videos, deduplicate, and extract representative frames."""

import json
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIELDDATA_DIR = PROJECT_ROOT / "fielddata"
OUT_ROOT = PROJECT_ROOT / "data_field"
RAW_FRAMES_DIR = OUT_ROOT / "raw_frames"
MANIFEST_PATH = OUT_ROOT / "video_manifest.json"
TEST_VIDEO = PROJECT_ROOT / "testdata" / "video1.mp4"


def inspect_video(path: Path) -> tuple[bool, int, float, tuple[int, int]]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return False, 0, 0.0, (0, 0)
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 10.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok = False
    if nf > 0 and w > 0 and h > 0:
        ok, frame = cap.read()
        ok = bool(ok and frame is not None)
    cap.release()
    return ok, nf, fps, (w, h)


def clean_videos() -> list[dict]:
    files = sorted(
        p
        for p in FIELDDATA_DIR.iterdir()
        if p.is_file() and (p.name.startswith("camera1_") or p.name.startswith("camera2_"))
    )
    groups: dict[tuple[str, str], list[Path]] = defaultdict(list)
    for p in files:
        m = re.match(r"^(camera[12])_(\d{8}_\d{6})", p.name)
        if not m:
            continue
        groups[(m.group(1), m.group(2))].append(p)

    # Reference signature of testdata/video1.mp4 to prevent data leakage
    test_sig = None
    if TEST_VIDEO.exists():
        cap = cv2.VideoCapture(str(TEST_VIDEO))
        tnf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, tnf // 2)
        tok, tframe = cap.read()
        cap.release()
        if tok:
            test_sig = (tnf, cv2.resize(cv2.cvtColor(tframe, cv2.COLOR_BGR2GRAY), (64, 48)))

    cleaned = []
    skipped = []
    for (cam, ts), plist in sorted(groups.items()):
        # Sort by file size descending so highest bitrate / complete copy is chosen first
        candidates = sorted(plist, key=lambda x: x.stat().st_size, reverse=True)
        chosen = None
        for p in candidates:
            ok, nf, fps, (w, h) = inspect_video(p)
            if ok:
                chosen = (p, nf, fps, w, h)
                break
        if chosen is None:
            skipped.append((cam, ts, [x.name for x in plist]))
            continue

        p, nf, fps, w, h = chosen
        is_test_dup = False
        if test_sig is not None and abs(nf - test_sig[0]) <= 2:
            cap = cv2.VideoCapture(str(p))
            cap.set(cv2.CAP_PROP_POS_FRAMES, nf // 2)
            ok, f = cap.read()
            cap.release()
            if ok:
                g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (64, 48))
                if float(np.mean(np.abs(g.astype(np.float32) - test_sig[1].astype(np.float32)))) < 5.0:
                    is_test_dup = True

        cleaned.append(
            {
                "video_id": f"{cam}_{ts}",
                "cam": cam,
                "timestamp": ts,
                "filename": p.name,
                "path": str(p),
                "size_mb": round(p.stat().st_size / 1024**2, 2),
                "frames": nf,
                "fps": round(fps, 2),
                "duration_s": round(nf / max(fps, 1.0), 1),
                "width": w,
                "height": h,
                "duplicates_dropped": len(plist) - 1,
                "matches_test_video": is_test_dup,
            }
        )

    print(f"Cleaned videos: {len(cleaned)} (from {len(files)} raw files, skipped groups: {len(skipped)})")
    test_dups = [v["video_id"] for v in cleaned if v["matches_test_video"]]
    if test_dups:
        print(f"WARNING - matches testdata/video1.mp4: {test_dups}")
    return cleaned


def extract_frames(cleaned: list[dict], step_sec: float = 1.0, min_diff: float = 2.0, max_per_video: int = 20) -> list[dict]:
    RAW_FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    total_saved = 0

    for entry in cleaned:
        cap = cv2.VideoCapture(entry["path"])
        nf = entry["frames"]
        fps = entry["fps"] or 10.0
        step = max(1, int(round(fps * step_sec)))

        # First pass: sample every `step` frames, filtering near-identical static frames
        candidates = []
        last_gray = None
        for fidx in range(0, nf, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 120))
            if last_gray is None:
                diff = 999.0
            else:
                diff = float(np.mean(np.abs(gray.astype(np.float32) - last_gray.astype(np.float32))))
            if diff >= min_diff or len(candidates) == 0:
                candidates.append((fidx, frame, diff))
                last_gray = gray

        # Ensure at least 2 frames for videos >= 2s
        if len(candidates) == 1 and nf >= 10:
            fidx = nf - 1
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if ok and frame is not None:
                candidates.append((fidx, frame, 0.0))
        cap.release()

        # Uniformly cap to max_per_video if needed
        if len(candidates) > max_per_video:
            idxs = np.linspace(0, len(candidates) - 1, max_per_video, dtype=int)
            candidates = [candidates[i] for i in idxs]

        saved_files = []
        for fidx, frame, _ in candidates:
            fname = f"{entry['video_id']}_f{fidx:04d}.jpg"
            out_path = RAW_FRAMES_DIR / fname
            cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            saved_files.append(fname)

        entry["extracted_frames"] = saved_files
        total_saved += len(saved_files)

    print(f"Total extracted frames: {total_saved} -> {RAW_FRAMES_DIR}")
    return cleaned


def build_screening_sheets(cleaned: list[dict], sheet_dir: Path, videos_per_sheet: int = 8) -> None:
    sheet_dir.mkdir(parents=True, exist_ok=True)
    for old in sheet_dir.glob("sheet_*.jpg"):
        old.unlink()

    tw, th = 280, 210
    cols = 4  # 4 frames per video row
    for s_idx in range(0, len(cleaned), videos_per_sheet):
        batch = cleaned[s_idx : s_idx + videos_per_sheet]
        rows = []
        for entry in batch:
            frames = entry["extracted_frames"]
            if not frames:
                continue
            pick_idxs = np.linspace(0, len(frames) - 1, min(cols, len(frames)), dtype=int)
            tiles = []
            for p_i, fi in enumerate(pick_idxs):
                img = cv2.imread(str(RAW_FRAMES_DIR / frames[fi]))
                tile = cv2.resize(img, (tw, th))
                if p_i == 0:
                    cv2.rectangle(tile, (0, 0), (tw, 24), (0, 0, 0), -1)
                    cv2.putText(
                        tile,
                        f"{entry['video_id']} ({entry['duration_s']}s, {len(frames)}f)",
                        (4, 17),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        (0, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                else:
                    cv2.rectangle(tile, (0, 0), (75, 20), (0, 0, 0), -1)
                    cv2.putText(
                        tile,
                        frames[fi].split("_")[-1].replace(".jpg", ""),
                        (4, 15),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )
                tiles.append(tile)
            while len(tiles) < cols:
                tiles.append(np.zeros((th, tw, 3), dtype=np.uint8))
            rows.append(np.hstack(tiles))
        if rows:
            sheet = np.vstack(rows)
            sheet_path = sheet_dir / f"sheet_{s_idx // videos_per_sheet + 1:02d}.jpg"
            cv2.imwrite(str(sheet_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    print(f"Saved screening sheets in {sheet_dir}")


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    cleaned = clean_videos()
    cleaned = extract_frames(cleaned, step_sec=1.0, min_diff=2.0, max_per_video=20)
    MANIFEST_PATH.write_text(json.dumps(cleaned, indent=2, ensure_ascii=False), encoding="utf-8")
    sheet_dir = Path(
        r"C:\Users\zhouy\.gemini\antigravity\brain\61dcb150-0bd8-4c6b-905e-13f57935633d\scratch\field_sheets"
    )
    build_screening_sheets(cleaned, sheet_dir)


if __name__ == "__main__":
    main()
