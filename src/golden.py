from src.prepare import *
import numpy as np
import random

G = Path("golden_test_set")
tasks = [
    "object_detection",
    "visual_anomaly",
    "classification",
    "audio_anomaly",
    "domain_shift",
]


def golden(d):
    pool = [r for r in cases(d) if r["split"].endswith("test")]
    random.Random(42).shuffle(pool)
    if d == "D01":
        seen_groups = {
            r["source"].split("/")[0] for r in cases(d) if r["split"] != "test"
        }
        pool = [r for r in pool if r["source"].split("/")[0] not in seen_groups]
        assert len(pool) >= 140
        normals = []
        for r in pool[120:140]:
            t = r["ground_truth"]["template"]
            normals.append(
                dict(
                    r,
                    case_id=r["case_id"] + "_ref",
                    input_path=t,
                    ground_truth={"boxes": []},
                    source=r["source"].replace(".jpg", "_temp.jpg"),
                )
            )
        pool = pool[:120] + normals
    if d in ("D02", "D03"):
        risk = json.loads((D / (d + "-neighbors.json")).read_text("utf8"))
        flagged = {x["sample"] for x in risk if x["correlation"] >= 0.995}
        pool = [r for r in pool if r["case_id"] not in flagged]
    if d == "D03":
        pool = [
            r
            for y in [0, 1]
            for r in [i for i in pool if i["ground_truth"]["y"] == y][:80]
        ]
    if d == "D04":
        pool = [
            r
            for machine in ["id_00", "id_02", "id_04", "id_06"]
            for y in [0, 1]
            for r in [
                i
                for i in pool
                if i["ground_truth"]["y"] == y and i["condition"] == machine
            ][:25]
        ]
    if d == "D05":
        pool = [
            r
            for dom in ["source", "target"]
            for section in ["00", "01", "02"]
            for y in [0, 1]
            for r in [
                i
                for i in pool
                if i["ground_truth"]["y"] == y and i["condition"] == section + "/" + dom
            ][:15]
        ]
    for r in pool:
        g = r["ground_truth"]
        y = g.get("y", int(bool(g.get("boxes"))))
        r["input_path"] = r["input_path"].replace(chr(92), "/")
        if d == "D01":
            if "template" in g:
                r["source"] = r["source"].replace(".jpg", "_test.jpg")
            b = g["boxes"]
            n = (
                1
                if not b
                else (
                    3
                    if min((i[2] - i[0]) * (i[3] - i[1]) for i in b) < 750
                    else 4 if {3, 4} <= set(i[4] for i in b) else 2
                )
            )
        if d == "D02":
            n = (
                5
                if not y
                else 7 if np.mean(np.asarray(Image.open(g["mask"])) > 0) < 0.002 else 6
            )
        if d == "D03":
            n = 8 if not y else 9
        if d == "D04":
            n = 11 + y
        if d == "D05":
            n = 15 if r["split"] == "source_test" else 16
        r["secondary"] = []
        if d == "D03" and y:
            r["secondary"] = ["GT10_pending_severity"]
        if d == "D04":
            r["secondary"] = ["GT13_0dB"] + (["GT14_pending_severity"] if y else [])
        if d == "D05":
            r["secondary"] = ["GT15_domain", "GT16_section"]
        r.update(
            scenario="GT%02d" % n,
            difficulty="hard" if n in [3, 4, 7, 16] else "standard",
            task_type=tasks[int(d[-1]) - 1],
            dataset_version="v1.0",
            review_status="source_label_pending_review",
            expected_output={
                "y": y,
                "criterion": (
                    "class + IoU >= 0.5"
                    if d == "D01"
                    else "predicted label == ground truth"
                ),
            },
        )
    return pool


def save():
    pool = [
        r for i in range(1, 6) if (D / f"D0{i}.json").exists() for r in golden(f"D0{i}")
    ]
    G.mkdir(exist_ok=True)
    p = G / "manifest.jsonl"
    p.write_bytes(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pool).encode()
    )
    dump(
        G / "versions/v1.0.json",
        dict(
            count=len(pool),
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            origin="work order 01, fixed test splits",
            status="candidate",
        ),
    )
    queue = []
    for d in sorted({a["dataset_id"] for a in pool}):
        items = [r for r in pool if r["dataset_id"] == d]
        sub = G / d
        sub.mkdir(exist_ok=True)
        (sub / "cases.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), "utf8"
        )
        random.Random(42).shuffle(items)
        chosen = list({r["scenario"]: r for r in items}.values())
        queue.extend(
            [
                r["case_id"]
                for r in (chosen + [i for i in items if i not in chosen])[
                    : (len(items) + 4) // 5
                ]
            ]
        )
    (G / "review").mkdir(exist_ok=True)
    dump(G / "review/sample20.json", queue)
    (G / "versions/changelog.md").write_text(
        "# v1.0 候选集\n首版保留来源标签。PCB 隔离来源组，D02、D03 排除与训练或验证集缩略图高度相关的候选。历史试跑不纳入本版。抽检队列按数据集向上取整并覆盖主场景。正式入库前需逐条人工签核。",
        "utf8",
    )
    print(Counter(r["scenario"] for r in pool))


if __name__ == "__main__":
    save()
