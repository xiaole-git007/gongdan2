import csv, hashlib, json, zipfile, tarfile, sys
from pathlib import Path
from collections import Counter
from PIL import Image

D = Path("datasets")
raw = D / "raw"


def dump(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), "utf8")
    tmp.replace(path)


def rows():
    p = D / "split_v1.csv"
    assert (
        hashlib.sha256(p.read_bytes()).hexdigest()
        == "d692b9bf11afde7dc5de4c8126cb1a41e10f0c75576d9f4b393b8719d14cf698"
    )
    return list(csv.DictReader(p.open(encoding="utf-8-sig")))


def cases(d):
    return json.loads((D / (d + ".json")).read_text("utf8"))


def visual():
    z = zipfile.ZipFile(raw / "pcb.zip")
    base = next(p[:-8] for p in z.namelist() if p.endswith("PCBData/test.txt"))
    cast = zipfile.ZipFile(raw / "cast")
    with tarfile.open(raw / "screw.tar.xz", "r|xz") as tar:
        for it in tar:
            if it.isfile() and it.name.endswith(".png"):
                p = D / "screw" / it.name
                assert (D / "screw").resolve() in p.resolve().parents
                p.parent.mkdir(exist_ok=True, parents=True)
                p.write_bytes(tar.extractfile(it).read())
    for d in ["D01", "D02", "D03"]:
        items = []
        seen = {}
        for r in rows():
            s = r["v1"]
            f = r["path"]
            label = r["label"]
            if r["dataset"] != d or s not in ["train", "val", "test"]:
                continue
            uid = d + "_" + str(len(items)).zfill(5)
            p = D / d / "images" / s / (uid + ".jpg")
            p.parent.mkdir(exist_ok=True, parents=True)
            gt = {}
            if d == "D01":
                p.write_bytes(z.read(base + f[:-4] + "_test.jpg"))
                gt["template"] = str(
                    p.parent.parent.parent / "templates" / (uid + ".jpg")
                )
                t = Path(gt["template"])
                t.parent.mkdir(exist_ok=True)
                t.write_bytes(z.read(base + f[:-4] + "_temp.jpg"))
                a = Path(f)
                lab = z.read(
                    base
                    + str(a.parent.parent.as_posix())
                    + "/"
                    + a.parent.name
                    + "_not/"
                    + a.stem
                    + ".txt"
                )
                assert (
                    hashlib.sha256(t.read_bytes() + lab).hexdigest()
                    == r["size_or_crc_and_pair_digest"].split()[1]
                )
                gt["boxes"] = []
                lines = []
                for line in lab.decode().splitlines():
                    if line.strip():
                        x, y, X, Y, k = map(int, line.split())
                        assert 0 <= x < X <= 640 and 0 <= y < Y <= 640 and 1 <= k <= 6
                        gt["boxes"].append([x, y, X, Y, k])
                        lines.append(
                            f"{k-1} {(x+X)/1280} {(y+Y)/1280} {(X-x)/640} {(Y-y)/640}"
                        )
                l = D / d / "labels" / s / (uid + ".txt")
                l.parent.mkdir(exist_ok=True, parents=True)
                l.write_text("\n".join(lines))
            if d == "D02":
                p = D / "screw" / f
                gt = dict(y=int(label != "good"), type=label)
                if gt["y"]:
                    m = Path(
                        str(p.as_posix())
                        .replace("/test/", "/ground_truth/")
                        .replace(".png", "_mask.png")
                    )
                    assert Image.open(m).size == Image.open(p).size
                    gt["mask"] = m.as_posix()
            if d == "D03":
                p.write_bytes(cast.read(f))
                gt = dict(y=int(label == "def_front"), type=label)
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            assert sha == r["image_sha256"] and seen.setdefault(sha, s) == s
            Image.open(p).load()
            items.append(
                dict(
                    case_id=uid,
                    dataset_id=d,
                    split=s,
                    input_path=p.as_posix(),
                    source=f,
                    ground_truth=gt,
                )
            )
        dump(D / (d + ".json"), items)
        print(d, len(items), len(items) - len(seen), flush=True)


if __name__ == "__main__":
    visual()
