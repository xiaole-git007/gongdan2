from src.prepare import *
from src.audio_data import parse


def inspect(items):
    errors = []
    for a in items:
        p = Path(a["input_path"])
        try:
            g = a["ground_truth"]
            if p.suffix == ".wav":
                x, n = parse(p.read_bytes())
                assert n == 1 and hashlib.sha256(x.tobytes()).hexdigest() == a["sha"]
                assert g["y"] == int(g["type"] in ("abnormal", "anomaly"))
            else:
                im = Image.open(p)
                im.load()
                if a["dataset_id"] == "D01":
                    assert im.size == (640, 640)
                    lab = Path(
                        str(p.as_posix()).replace("/images/", "/labels/")
                    ).with_suffix(".txt")
                    lines = lab.read_text().splitlines()
                    assert len(lines) == len(g["boxes"])
                    for line, (x, y, X, Y, k) in zip(lines, g["boxes"]):
                        assert list(map(float, line.split())) == [
                            k - 1,
                            (x + X) / 1280,
                            (y + Y) / 1280,
                            (X - x) / 640,
                            (Y - y) / 640,
                        ]
                elif a["dataset_id"] == "D02":
                    assert im.size == (1024, 1024)
                    if g["y"]:
                        m = Image.open(g["mask"])
                        assert im.size == m.size and m.getbbox()
                else:
                    assert im.size == (300, 300) and g["y"] == int(
                        Path(a["source"]).parent.name == "def_front"
                    )
        except Exception as e:
            errors.append({"case": a["case_id"], "file": str(p), "error": repr(e)})
    return errors
