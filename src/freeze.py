"""Read the five teaching archives without extracting or distributing samples."""

import argparse
import csv
import hashlib
import io
import json
import tarfile
import wave
import zipfile
import zlib
from collections import Counter
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def image_size(blob):
    from PIL import Image

    with Image.open(io.BytesIO(blob)) as image:
        image.load()
        return "%dx%d" % image.size


def scan(src):
    rows, boxes, audio = [], {}, {}

    def add(dataset, split, label, path, blob=None, detail=""):
        rows.append(
            [
                dataset,
                split,
                label,
                path,
                digest(blob) if blob is not None else "",
                detail,
            ]
        )

    with zipfile.ZipFile(src / "pcb.zip") as z:
        base = next(
            p[: -len("trainval.txt")]
            for p in z.namelist()
            if p.endswith("PCBData/trainval.txt")
        )
        for split in ("trainval", "test"):
            counts = Counter()
            for line in z.read(base + split + ".txt").decode().splitlines():
                f, a = line.split()
                b, t = [z.read(base + f[:-4] + u + ".jpg") for u in ("_test", "_temp")]
                if image_size(b) != "640x640" or image_size(t) != "640x640":
                    raise ValueError(f)
                lab = z.read(base + a)
                for r in lab.decode().splitlines():
                    if r.strip():
                        x, y, X, Y, k = map(int, r.split())
                        if not (
                            0 <= x < X <= 640 and 0 <= y < Y <= 640 and 1 <= k <= 6
                        ):
                            raise ValueError((a, r))
                        counts[k] += 1
                add("D01", split, "pair", f, b, "640x640 " + digest(t + lab))
            boxes[split] = dict(counts)

    with tarfile.open(src / "screw.tar.xz", "r|xz") as tar:
        for item in tar:
            if item.isfile() and item.name.endswith(".png"):
                b = tar.extractfile(item).read()
                p, label = item.name.split("/")[-3:-1]
                add("D02", p, label, item.name, b, image_size(b))
    paths = {r[3] for r in rows if r[0] == "D02"}
    for d, p, label, f, *_ in rows:
        if d == "D02" and p == "test" and label != "good":
            mask = f.replace("/test/", "/ground_truth/").replace(".png", "_mask.png")
            if mask not in paths:
                raise ValueError(mask)

    with zipfile.ZipFile(src / "cast") as z:
        for f in z.namelist():
            if f.lower().endswith((".jpeg", ".jpg")):
                b = z.read(f)
                p = f.split("/")[-3] if "casting_data/" in f else "raw"
                add("D03", p, f.split("/")[-2], f, b, image_size(b))

    for name, d in [("pump", "D04"), ("due", "D05")]:
        with zipfile.ZipFile(src / (name + ".zip")) as z:
            files = [i for i in z.infolist() if i.filename.endswith(".wav")]
            for i in files:
                f = i.filename
                if d == "D04":
                    _, machine, label, n = f.split("/")
                    p = (
                        "test"
                        if label == "abnormal"
                        else ("test", "val", "train")[min(2, int(n[:-4]) // 100)]
                    )
                    label = machine + "/" + label
                else:
                    s = f.split("/")[-1].split("_")
                    p, label = f.split("/")[1], "/".join([s[1], s[2], s[4]])
                add(d, p, label, f, detail="CRC32 %08x" % i.CRC)
            # Full archives use ZipFile. A directory-only snapshot needs a separate first range.
            head = src / (name + "head")
            if files[0].header_offset < 0 and head.exists():
                h = head.read_bytes()
                offset = h.index(files[0].filename.encode()) - 30
                if offset < 0 or h[offset : offset + 4] != b"PK\x03\x04":
                    raise ValueError("Invalid ZIP prefix")
                start = (
                    offset
                    + 30
                    + len(files[0].filename.encode())
                    + int.from_bytes(h[offset + 28 : offset + 30], "little")
                )
                raw = zlib.decompress(h[start : start + files[0].compress_size], -15)
                if zlib.crc32(raw) != files[0].CRC:
                    raise ValueError("CRC mismatch")
            else:
                raw = z.read(files[0])
            from scipy.io import wavfile
            rate, pcm = wavfile.read(io.BytesIO(raw))
            audio[d] = dict(
                channels=1 if pcm.ndim == 1 else pcm.shape[1],
                hz=rate,
                frames=len(pcm),
                sample_bytes=pcm.itemsize,
            )
    return sorted(rows), boxes, audio


def freeze(rows):
    test = {r[4] for r in rows if r[0:2] == ["D03", "test"]}
    for row in rows:
        d, s, _, path, sha, _ = row
        if d == "D03" and s == "train" and sha in test:
            s = "exclude"
        elif d == "D03" and s == "raw":
            s = "archive"
        elif s in ("trainval", "train") and d in ("D01", "D02", "D03"):
            key = sha if d == "D03" else path
            s = "val" if int(digest(key.encode()), 16) % 5 == 0 else "train"
        yield row + [s]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    rows, boxes, audio = scan(args.archives)
    names = [
        "dataset",
        "split",
        "label",
        "path",
        "image_sha256",
        "size_or_crc_and_pair_digest",
    ]
    counts = Counter()
    output = args.output / "split_v1.csv"
    with output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(names + ["v1"])
        for row in freeze(rows):
            writer.writerow(row)
            counts[row[0] + "/" + row[-1]] += 1
    print(
        json.dumps(
            dict(
                counts=counts,
                boxes=boxes,
                first_wav=audio,
                sha256=digest(output.read_bytes()),
            ),
            indent=2,
            sort_keys=True,
        )
    )
