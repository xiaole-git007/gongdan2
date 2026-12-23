"""Run from repository root, after full baseline inference. Uses real samples."""

from src.api import *
from src.checks import inspect
from src.freeze import freeze
from fastapi.testclient import TestClient
from unittest.mock import patch
import tempfile, os

client = TestClient(app)
R = Path("reports/local")
R.mkdir(exist_ok=True, parents=True)
log = []


def check(n, title, fn):
    record = dict(
        id=f"TC{n:02}",
        title=title,
        started=now(),
        executor="Python / FastAPI TestClient",
        log="reports/local/tests.json",
    )
    try:
        ok, actual = fn()
        record.update(status="PASS" if ok else "FAIL", actual=actual)
    except Exception:
        record.update(status="ERROR", actual=traceback.format_exc())
    log.append(record)
    dump(R / "tests.json", log)
    print(record["id"], record["status"], str(record["actual"])[:200], flush=True)


def data(d):
    pool = cases(d)
    err = inspect(pool)
    dump(R / (d + "-errors.json"), err)
    return not err and len(pool) > 0, dict(count=len(pool), errors=err[:4])


def inject(kind):
    with tempfile.TemporaryDirectory(dir=R) as folder:
        p = Path(folder) / "fixture.jpg"
        a = dict(cases("D01")[0], case_id="fixture_" + kind)
        p.write_bytes(
            b"not a jpeg" if kind == "broken" else Path(a["input_path"]).read_bytes()
        )
        e = inspect([dict(a, input_path=str(p)), cases("D01")[1]])
        return (
            len(e) == 1
            and ("FileNotFoundError" if kind == "missing" else "UnidentifiedImageError")
            in e[0]["error"],
            e,
        )


def repeat():
    frozen = rows()

    def again():
        pool = [list(a.values())[:-1] for a in rows()]
        return [r[-1] for r in freeze(pool)]

    x = again()
    y = again()
    return x == y == [a["v1"] for a in frozen], dict(
        rows=len(x), hash=checksum(D / "split_v1.csv")
    )


def api(payload):
    return client.post("/api/tasks", json=payload)


def submit(batch=False):
    resp = api(
        dict(
            dataset_id="D03",
            model_version="v0.2.0",
            case_id=None if batch else golden("D03")[0]["case_id"],
        )
    )
    a = task(resp.json()["task_id"])
    return resp.status_code == 202 and a["status"] == "completed" and a[
        "success"
    ] + len(a["failures"]) == a["requested"] == (160 if batch else 1), {
        k: v for k, v in a.items() if k != "items"
    }


def bad_version():
    r = api(dict(dataset_id="D01", model_version="v999"))
    with db() as con:
        q = con.execute(
            "select detail from events where kind='error' order by rowid desc limit 1"
        ).fetchone()
    return r.status_code == 404 and "模型版本" in q[0], q


def reject():
    before = len(list(E.glob("*/run.json")))
    x = api({"dataset_id": "D01"})
    return x.status_code == 422 and len(list(E.glob("*/run.json"))) == before, x.json()


def mini(d, group):
    a = next(r for r in samples[d] if r["scenario"] == group)
    resp = client.get(f"/api/evidence/{a['task_id']}/{a['case_id']}/pred")
    summary = {
        k: a.get(k)
        for k in [
            "case_id",
            "task_id",
            "score",
            "threshold",
            "pred",
            "expected_output",
            "error",
            "mask_iou",
            "matches",
        ]
    }
    if d == "D01":
        ok = bool(a["matches"]) if group == "GT02" else True
    elif group == "GT06":
        ok = Path(a["heat"]).exists() and "pixel_AUROC" in baseline[d]["metrics"]
    else:
        ok = a["pred"] == a["expected_output"]["y"]
    return ok and resp.status_code == 200, summary


def noise():
    a = samples["D04"]
    return len(a) == 200, dict(
        dB=0,
        FP=sum(r["error"] == "误报" for r in a),
        FN=sum(r["error"] == "漏检" for r in a),
    )


def domain():
    m = baseline["D05"]["metrics"]
    return sum("/" in k and "AUROC" in k for k in m) == 6, m


def trace():
    r = samples["D01"][0]
    t = r["task_id"]
    v = client.get(f"/api/tasks/{t}/case/{r['case_id']}").json()
    return v == r and Path(v["input_path"]).exists() and v["model_version"] == baseline[
        "D01"
    ]["model_version"], [t, v["case_id"], v["source"], v["model_version"]]


def replay_all():
    out = {
        d: client.get("/api/tasks/" + m["task_id"] + "/replay").json() == m["metrics"]
        for d, m in baseline.items()
    }
    return len(out) == 5 and all(out.values()), out


def export_report():
    m = baseline["D01"]
    r = client.get("/api/tasks/" + m["task_id"] + "/report")
    (R / "D01-export.json").write_bytes(r.content)
    return r.json() == m, m["task_id"]


def clone():
    a = read(R / "clone.json")
    return a["success"] == 1 and a["model_sha"] == baseline["D03"]["sha256"], a


def fault():
    with tempfile.TemporaryDirectory(dir=R) as tmp:
        cur = Path.cwd()
        try:
            os.chdir(tmp)
            with patch(
                "src.infer.checksum", return_value=baseline["D03"]["sha256"]
            ), patch(
                "src.infer.predict", side_effect=RuntimeError("TC26 injected fault")
            ):
                a = run("D03", samples["D03"][:1])
                m = read(E / a["task_id"] / "run.json")
        finally:
            os.chdir(cur)
    dump(R / "TC26.json", m)
    return m["status"] == "failed" and "TC26" in str(m["failures"]), m


if __name__ == "__main__":
    baseline = read(R / "baseline.json")
    samples = {d: results(m["task_id"]) for d, m in baseline.items()}
    for i, name in enumerate(["PCB 图框配对", "螺丝与掩膜", "叶轮标签", "水泵波形"], 1):
        check(i, name, lambda: data(f"D0{i}"))
    check(5, "损坏输入隔离", lambda: inject("broken"))
    check(6, "缺失标注定位", lambda: inject("missing"))
    check(7, "两次划分与冻结清单一致", repeat)
    for i, (d, g) in enumerate(
        [
            ("D01", "GT02"),
            ("D01", "GT01"),
            ("D02", "GT05"),
            ("D02", "GT06"),
            ("D03", "GT08"),
            ("D03", "GT09"),
            ("D04", "GT11"),
            ("D04", "GT12"),
        ],
        8,
    ):
        check(i, d + " " + g + " 推理对照", lambda: mini(d, g))
    for i, (title, fn) in enumerate(
        [
            ("0 dB 误报与漏检", noise),
            ("六工况对比", domain),
            ("合法请求", submit),
            ("缺参阻断", reject),
            ("模型版本错误", bad_version),
            ("批量计数", lambda: submit(True)),
            ("单条反查", trace),
            ("五组指标复算", replay_all),
            ("PCB 报告导出", export_report),
            ("克隆运行", clone),
            ("异常注入与日志", fault),
        ],
        16,
    ):
        check(i, title, fn)
    print(Counter(a["status"] for a in log))
