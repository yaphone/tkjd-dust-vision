"""Build visually annotated, session-split YOLO dataset from cleaned camera1/camera2 field videos."""

import json
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FIELD = PROJECT_ROOT / "data_field"
CAND_DIR = DATA_FIELD / "candidates"
RAW_FRAMES_DIR = DATA_FIELD / "raw_frames"
MANIFEST_PATH = DATA_FIELD / "video_manifest.json"
INDEX_PATH = Path(
    r"C:\Users\zhouy\.gemini\antigravity\brain\61dcb150-0bd8-4c6b-905e-13f57935633d\scratch\label_grids\index.json"
)
VERIFY_DIR = Path(
    r"C:\Users\zhouy\.gemini\antigravity\brain\61dcb150-0bd8-4c6b-905e-13f57935633d\scratch\verify_boxes"
)

# Visually verified annotations on candidate IDs #001..#294:
#   list of [x1, y1, x2, y2] in normalized [0, 1] -> positive dust boxes
#   [] -> verified clean negative frame
#   "skip" -> occluded / overexposed / ambiguous frame (excluded)
CAND_ANNOTATIONS: dict[int, list[list[float]] | str] = {
    # Grid 01: c1:173849
    1: [], 2: [], 3: [], 4: [],
    5: [[0.42, 0.22, 0.72, 0.65]],
    6: [[0.44, 0.30, 0.68, 0.62]],
    7: [[0.44, 0.35, 0.65, 0.62]],
    8: [],
    9: [[0.00, 0.25, 0.85, 0.85]],
    10: [], 11: [], 12: [],
    # Grid 02: c1:180649
    13: [], 14: [],
    15: [[0.42, 0.43, 0.72, 0.65]],
    16: [[0.42, 0.43, 0.75, 0.68]],
    17: [[0.40, 0.42, 0.72, 0.66]],
    18: [[0.42, 0.42, 0.75, 0.66]],
    19: [[0.43, 0.42, 0.72, 0.66]],
    20: [[0.42, 0.33, 0.78, 0.68]],
    21: [[0.38, 0.22, 0.76, 0.66]],
    22: [[0.35, 0.24, 0.82, 0.68]],
    23: [[0.44, 0.35, 0.75, 0.65]],
    24: [[0.45, 0.36, 0.74, 0.65]],
    # Grid 03: c1:180925
    25: [], 26: [], 27: [], 28: [], 29: [], 30: [], 31: [], 32: [], 33: [], 34: [], 35: [],
    36: [[0.42, 0.25, 0.78, 0.62]],
    # Grid 04: c1:182624
    37: [], 38: [],
    39: [[0.25, 0.38, 0.88, 0.82]],
    40: [[0.32, 0.38, 0.88, 0.80]],
    41: "skip",
    42: [],
    43: "skip",
    44: "skip",
    45: [[0.38, 0.35, 0.68, 0.63]],
    46: [[0.38, 0.35, 0.68, 0.63]],
    47: [[0.38, 0.35, 0.68, 0.63]],
    48: [[0.40, 0.25, 0.66, 0.48]],
    # Grid 05: c1:183713 (#49), c1:183800 (#50..60)
    49: [[0.36, 0.52, 0.62, 0.80]],
    50: [[0.35, 0.22, 0.66, 0.44]],
    51: [],
    52: [[0.42, 0.26, 0.68, 0.62]],
    53: [],
    54: [[0.40, 0.24, 0.68, 0.62]],
    55: [[0.32, 0.42, 0.82, 0.72]],
    56: [], 57: [], 58: [], 59: [], 60: [],
    # Grid 06: c1:183800 (#61), c1:184706 (#62..72)
    61: [], 62: [],
    63: "skip",
    64: [[0.42, 0.40, 0.72, 0.64]],
    65: [[0.42, 0.40, 0.70, 0.63]],
    66: [[0.42, 0.36, 0.68, 0.62]],
    67: [[0.35, 0.10, 0.98, 0.75]],
    68: [[0.22, 0.25, 0.98, 0.98]],
    69: [[0.38, 0.35, 0.68, 0.63]],
    70: [[0.38, 0.35, 0.68, 0.63]],
    71: [[0.38, 0.35, 0.68, 0.63]],
    72: [[0.22, 0.12, 0.98, 0.88]],
    # Grid 07: c1:184706 (#73), c1:190953 (#74..84)
    73: [[0.18, 0.00, 0.96, 0.65]],
    74: [], 75: [], 76: [], 77: [], 78: [], 79: [], 80: [], 81: [], 82: [],
    83: [[0.46, 0.25, 0.72, 0.62]],
    84: [[0.45, 0.24, 0.72, 0.62]],
    # Grid 08: c1:190953 (#85), c1:230829 (#86..93), c1:230955 (#94..96)
    85: [[0.44, 0.22, 0.70, 0.62]],
    86: [], 87: [], 88: [], 89: [], 90: [], 91: [], 92: [], 93: [],
    94: "skip", 95: "skip", 96: "skip",
    # Grid 09: c1:230955 (#97..101), c1:231020 (#102..108)
    97: "skip", 98: "skip", 99: "skip", 100: "skip", 101: "skip",
    102: [[0.36, 0.15, 1.00, 1.00]],
    103: [[0.35, 0.15, 1.00, 1.00]],
    104: [[0.35, 0.20, 1.00, 1.00]],
    105: [[0.35, 0.20, 1.00, 1.00]],
    106: [[0.35, 0.22, 1.00, 1.00]],
    107: [[0.35, 0.25, 1.00, 1.00]],
    108: [[0.35, 0.28, 1.00, 1.00]],
    # Grid 10: c1:231020 (#109..113), c1:231202 (#114..120)
    109: [[0.32, 0.35, 1.00, 1.00]],
    110: [[0.32, 0.42, 0.98, 0.96]],
    111: [[0.35, 0.44, 0.96, 0.92]],
    112: [[0.35, 0.44, 0.92, 0.86]],
    113: [[0.35, 0.44, 0.92, 0.86]],
    114: [[0.35, 0.32, 0.98, 0.95]],
    115: [[0.36, 0.36, 0.88, 0.85]],
    116: [[0.34, 0.30, 0.98, 0.95]],
    117: [[0.25, 0.28, 0.98, 0.98]],
    118: [[0.25, 0.25, 0.98, 0.98]],
    119: [[0.28, 0.24, 0.98, 0.98]],
    120: [[0.25, 0.20, 0.98, 0.98]],
    # Grid 11: c1:231202 (#121), c1:233213 (#122..131), c1:000401 (#132)
    121: [[0.32, 0.16, 0.98, 0.95]],
    122: [[0.42, 0.32, 0.72, 0.58]],
    123: [[0.42, 0.32, 0.72, 0.58]],
    124: [[0.42, 0.32, 0.72, 0.58]],
    125: [[0.36, 0.28, 0.78, 0.68]],
    126: [[0.36, 0.30, 0.78, 0.72]],
    127: [[0.36, 0.24, 0.76, 0.64]],
    128: [[0.38, 0.24, 0.76, 0.62]],
    129: [[0.38, 0.20, 0.76, 0.62]],
    130: [[0.38, 0.20, 0.85, 0.62]],
    131: [[0.38, 0.22, 0.78, 0.62]],
    132: [[0.40, 0.34, 0.68, 0.66]],
    # Grid 12: c1:000401 (#133..141), c1:183143 (#142..144)
    133: [[0.36, 0.30, 0.75, 0.66]],
    134: [[0.36, 0.26, 0.82, 0.72]],
    135: [[0.36, 0.24, 0.96, 0.72]],
    136: [[0.22, 0.22, 0.96, 0.68]],
    137: [[0.35, 0.22, 0.78, 0.65]],
    138: [[0.40, 0.28, 0.68, 0.64]],
    139: [[0.36, 0.24, 0.76, 0.65]],
    140: [[0.38, 0.26, 0.72, 0.65]],
    141: [[0.38, 0.26, 0.72, 0.65]],
    142: [], 143: [], 144: [],
    # Grid 13: c1:183143 (#145..149), c2:173849 (#150..156)
    145: [[0.45, 0.22, 0.66, 0.56]],
    146: [[0.44, 0.22, 0.72, 0.66]],
    147: [[0.44, 0.24, 0.72, 0.58]],
    148: [[0.44, 0.24, 0.70, 0.58]],
    149: [[0.44, 0.24, 0.70, 0.58]],
    150: [], 151: [], 152: [], 153: [], 154: [],
    155: [[0.45, 0.25, 0.66, 0.62]],
    156: [[0.40, 0.14, 0.76, 0.64]],
    # Grid 14: c2:173849 (#157..161), c2:180649 (#162..168)
    157: [[0.44, 0.22, 0.70, 0.62]],
    158: [[0.42, 0.14, 0.85, 0.68]],
    159: [[0.44, 0.20, 0.72, 0.62]],
    160: [[0.44, 0.18, 0.74, 0.62]],
    161: [[0.44, 0.08, 0.78, 0.34]],
    162: [], 163: [], 164: [], 165: [], 166: [],
    167: "skip", 168: "skip",
    # Grid 15: c2:180649 (#169..173), c2:180925 (#174..180)
    169: [[0.42, 0.28, 0.74, 0.62]],
    170: [[0.40, 0.14, 0.88, 0.64]],
    171: [[0.42, 0.34, 0.74, 0.62]],
    172: [[0.42, 0.34, 0.74, 0.62]],
    173: [[0.42, 0.34, 0.74, 0.62]],
    174: [], 175: [], 176: [], 177: [], 178: [], 179: [], 180: [],
    # Grid 16: c2:180925 (#181..185), c2:182624 (#186..192)
    181: [], 182: [], 183: [], 184: [],
    185: [[0.44, 0.24, 0.72, 0.60]],
    186: [[0.42, 0.32, 0.72, 0.60]],
    187: "skip",
    188: [[0.42, 0.35, 0.72, 0.60]],
    189: [[0.42, 0.35, 0.72, 0.60]],
    190: [[0.42, 0.35, 0.72, 0.60]],
    191: [[0.42, 0.35, 0.72, 0.60]],
    192: [[0.42, 0.35, 0.72, 0.60]],
    # Grid 17: c2:182624 (#193..195), c2:183713 (#196), c2:183800 (#197..204)
    193: [[0.42, 0.35, 0.72, 0.60]],
    194: [[0.42, 0.35, 0.72, 0.60]],
    195: [[0.42, 0.35, 0.72, 0.60]],
    196: [[0.38, 0.42, 0.66, 0.65]],
    197: [], 198: [], 199: [], 200: [], 201: [],
    202: [[0.44, 0.14, 0.85, 0.60]],
    203: [],
    204: [[0.44, 0.25, 0.72, 0.58]],
    # Grid 18: c2:183800 (#205..206), c2:184706 (#207..216)
    205: [],
    206: [[0.44, 0.26, 0.72, 0.58]],
    207: [], 208: [], 209: [], 210: [],
    211: [[0.44, 0.34, 0.72, 0.58]],
    212: [[0.44, 0.00, 0.96, 0.58]],
    213: [[0.44, 0.15, 0.96, 0.60]],
    214: "skip", 215: "skip",
    216: [[0.44, 0.34, 0.72, 0.58]],
    # Grid 19: c2:184706 (#217..218), c2:190953 (#219..228)
    217: [[0.44, 0.00, 0.98, 0.62]],
    218: [[0.00, 0.00, 0.95, 0.95]],
    219: [], 220: [], 221: [], 222: [], 223: [], 224: [], 225: [], 226: [], 227: [],
    228: [[0.46, 0.28, 0.72, 0.58]],
    # Grid 20: c2:190953 (#229..230), c2:230829 (#231..238), c2:230955 (#239..240)
    229: [[0.46, 0.24, 0.72, 0.56]],
    230: [[0.46, 0.22, 0.72, 0.56]],
    231: [], 232: [], 233: [], 234: [], 235: [], 236: [], 237: [], 238: [],
    239: [[0.00, 0.14, 0.35, 0.48]],
    240: [[0.00, 0.16, 0.38, 0.50]],
    # Grid 21: c2:230955 (#241..246), c2:231020 (#247..252)
    241: "skip", 242: "skip", 243: "skip", 244: "skip", 245: "skip", 246: "skip",
    247: [[0.62, 0.08, 1.00, 0.55]],
    248: [[0.62, 0.08, 1.00, 0.58]],
    249: [[0.62, 0.08, 1.00, 0.58]],
    250: [[0.62, 0.08, 1.00, 0.58]],
    251: [[0.62, 0.12, 1.00, 0.58]],
    252: [[0.62, 0.14, 1.00, 0.58]],
    # Grid 22: c2:231020 (#253..258), c2:231202 (#259..264)
    253: [[0.62, 0.15, 1.00, 0.58]],
    254: "skip", 255: "skip", 256: "skip", 257: "skip", 258: "skip",
    259: [[0.42, 0.34, 0.72, 0.62]],
    260: [[0.40, 0.32, 0.75, 0.62]],
    261: [[0.36, 0.20, 0.96, 0.64]],
    262: [[0.36, 0.12, 0.98, 0.64]],
    263: [[0.35, 0.14, 0.98, 0.68]],
    264: [[0.36, 0.14, 0.98, 0.68]],
    # Grid 23: c2:231202 (#265..266), c2:233213 (#267..276)
    265: [[0.36, 0.16, 0.96, 0.68]],
    266: [[0.36, 0.14, 0.92, 0.66]],
    267: [[0.40, 0.30, 0.72, 0.58]],
    268: [[0.40, 0.30, 0.72, 0.58]],
    269: [[0.38, 0.28, 0.75, 0.58]],
    270: [[0.36, 0.08, 0.92, 0.60]],
    271: [[0.36, 0.08, 0.96, 0.62]],
    272: [[0.36, 0.24, 0.85, 0.62]],
    273: [[0.38, 0.22, 0.82, 0.60]],
    274: [[0.38, 0.16, 0.78, 0.60]],
    275: [[0.36, 0.14, 0.85, 0.62]],
    276: [[0.36, 0.16, 0.98, 0.64]],
    # Grid 24: c2:000401 (#277..286), c2:183143 (#287..288)
    277: [[0.44, 0.32, 0.72, 0.60]],
    278: [[0.42, 0.30, 0.74, 0.60]],
    279: [[0.36, 0.26, 0.80, 0.62]],
    280: [[0.35, 0.22, 0.85, 0.62]],
    281: [[0.15, 0.14, 0.85, 0.62]],
    282: [[0.10, 0.16, 0.85, 0.62]],
    283: [[0.10, 0.16, 0.85, 0.62]],
    284: [[0.08, 0.18, 0.88, 0.62]],
    285: [[0.18, 0.24, 0.85, 0.62]],
    286: [[0.26, 0.24, 0.82, 0.62]],
    287: [], 288: [],
    # Grid 25: c2:183143 (#289..294)
    289: [],
    290: [[0.46, 0.28, 0.66, 0.56]],
    291: [[0.46, 0.24, 0.68, 0.58]],
    292: [[0.44, 0.26, 0.68, 0.58]],
    293: [[0.44, 0.24, 0.72, 0.58]],
    294: [[0.44, 0.24, 0.72, 0.58]],
}

# Leak-free split strictly by timestamp session (camera1 & camera2 of same event stay together)
# Note: 20261217_175222 (matches testdata/video1.mp4) is completely excluded from train/val/test here!
EXCLUDED_SESSIONS = {"20261217_175222"}

VAL_SESSIONS = {
    # Dusty (2 sessions: hatch puff + heavy cloud)
    "20261217_184706",
    "20261217_233213",
    # Clean (5 diverse sessions: open/closed/wet/glare)
    "20261217_175320",
    "20261217_214952",
    "20261217_232134",
    "20261218_005359",
    "20261218_191053",
}

TEST_SESSIONS = {
    # Dusty (1 session: rising + drifting dust cloud)
    "20261218_000401",
    # Clean (4 diverse sessions: open/closed/wet)
    "20261217_220725",
    "20261217_233549",
    "20261218_181832",
    "20261218_221955",
}


def session_to_split(ts: str) -> str | None:
    if ts in EXCLUDED_SESSIONS:
        return None
    if ts in VAL_SESSIONS:
        return "val"
    if ts in TEST_SESSIONS:
        return "test"
    return "train"


def to_yolo_line(box: list[float]) -> str:
    x1, y1, x2, y2 = box
    xc = (x1 + x2) / 2.0
    yc = (y1 + y2) / 2.0
    w = x2 - x1
    h = y2 - y1
    assert 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0, f"Invalid box: {box}"
    return f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def main() -> None:
    index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert len(index) == len(CAND_ANNOTATIONS), f"Index {len(index)} != annotations {len(CAND_ANNOTATIONS)}"

    # Clear previous built dataset folders
    for sub in ("images", "labels"):
        d = DATA_FIELD / sub
        if d.exists():
            shutil.rmtree(d)
        for split in ("train", "val", "test"):
            (d / split).mkdir(parents=True, exist_ok=True)

    stats = defaultdict(lambda: {"pos": 0, "neg": 0, "boxes": 0, "c1": 0, "c2": 0})
    pos_verify_items = []
    dusty_sessions_seen = set()

    # 1. Add annotated candidate frames from the 15 dusty sessions
    for rec in index:
        cid = rec["id"]
        ts = rec["timestamp"]
        dusty_sessions_seen.add(ts)
        split = session_to_split(ts)
        if split is None:
            continue
        ann = CAND_ANNOTATIONS[cid]
        if ann == "skip":
            continue

        src = CAND_DIR / rec["filename"]
        dst_img = DATA_FIELD / "images" / split / rec["filename"]
        dst_lbl = DATA_FIELD / "labels" / split / (Path(rec["filename"]).stem + ".txt")
        shutil.copy2(src, dst_img)

        lines = [to_yolo_line(b) for b in ann]
        dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        if lines:
            stats[split]["pos"] += 1
            stats[split]["boxes"] += len(lines)
            pos_verify_items.append((cid, rec["filename"], src, ann, split))
        else:
            stats[split]["neg"] += 1
        stats[split]["c1" if rec["cam"] == "camera1" else "c2"] += 1

    # 2. Add visually verified clean frames from the 27 pure-clean sessions (up to 5 evenly spaced frames/video)
    for entry in manifest:
        ts = entry["timestamp"]
        if ts in dusty_sessions_seen or ts in EXCLUDED_SESSIONS:
            continue
        split = session_to_split(ts)
        if split is None:
            continue
        frames = entry["extracted_frames"]
        if not frames:
            continue
        pick = np.linspace(0, len(frames) - 1, min(5, len(frames)), dtype=int)
        for fi in sorted(set(pick.tolist())):
            fname = frames[fi]
            src = RAW_FRAMES_DIR / fname
            dst_img = DATA_FIELD / "images" / split / fname
            dst_lbl = DATA_FIELD / "labels" / split / (Path(fname).stem + ".txt")
            shutil.copy2(src, dst_img)
            dst_lbl.write_text("", encoding="utf-8")
            stats[split]["neg"] += 1
            stats[split]["c1" if entry["cam"] == "camera1" else "c2"] += 1

    # Write data_field/data.yaml and classes.txt
    yaml_text = (
        f"path: {DATA_FIELD.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "nc: 1\n"
        "names: ['dust']\n"
    )
    (DATA_FIELD / "data.yaml").write_text(yaml_text, encoding="utf-8")
    (DATA_FIELD / "classes.txt").write_text("dust\n", encoding="utf-8")

    # Save visual verification sheets of sampled positive boxes (every 5th positive -> ~32 samples across 2 sheets)
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    for old in VERIFY_DIR.glob("*.jpg"):
        old.unlink()
    tw, th = 320, 240
    step = max(1, len(pos_verify_items) // 24)
    sampled = pos_verify_items[::step][:24]
    for s in range(0, len(sampled), 12):
        batch = sampled[s : s + 12]
        tiles = []
        for cid, fname, src, boxes, split in batch:
            img = cv2.imread(str(src))
            tile = cv2.resize(img, (tw, th))
            for x1, y1, x2, y2 in boxes:
                cv2.rectangle(
                    tile,
                    (int(x1 * tw), int(y1 * th)),
                    (int(x2 * tw), int(y2 * th)),
                    (0, 255, 0),
                    2,
                )
            cv2.rectangle(tile, (0, 0), (190, 18), (0, 0, 0), -1)
            cv2.putText(
                tile,
                f"#{cid:03d} [{split}] {fname[:16]}",
                (3, 13),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            tiles.append(tile)
        while len(tiles) < 12:
            tiles.append(np.zeros((th, tw, 3), dtype=np.uint8))
        sheet = np.vstack([np.hstack(tiles[r * 4 : (r + 1) * 4]) for r in range(3)])
        cv2.imwrite(str(VERIFY_DIR / f"verify_{s // 12 + 1:02d}.jpg"), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    print("=== data_field YOLO Dataset Summary ===")
    tot_img = tot_pos = tot_neg = 0
    for split in ("train", "val", "test"):
        st = stats[split]
        n = st["pos"] + st["neg"]
        tot_img += n
        tot_pos += st["pos"]
        tot_neg += st["neg"]
        print(
            f"  [{split:5s}] total={n:3d} (pos={st['pos']:3d}, neg={st['neg']:3d}, pos_ratio={st['pos']/max(n,1)*100:4.1f}%) "
            f"| cam1={st['c1']:3d}, cam2={st['c2']:3d} | boxes={st['boxes']}"
        )
    print(f"  [ALL  ] total={tot_img:3d} (pos={tot_pos:3d}, neg={tot_neg:3d}, pos_ratio={tot_pos/max(tot_img,1)*100:4.1f}%)")
    print(f"Verification sheets saved to {VERIFY_DIR}")


if __name__ == "__main__":
    main()
