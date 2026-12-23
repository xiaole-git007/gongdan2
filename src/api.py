from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler
from pydantic import BaseModel, Field
from typing import Optional, Literal
from src.infer import *
from src.evidence import image
import sqlite3, threading, re

app = FastAPI(title="工单 02 · 质检验证", version="1.0")
E = Path("experiments")
E.mkdir(exist_ok=True)
lock = threading.Lock()


def db():
    return sqlite3.connect(E / "audit.sqlite")


with db() as con:
    con.execute("create table if not exists events(ts,kind,ref,detail)")


def record(kind, ref, detail):
    with db() as con:
        con.execute(
            "insert into events values(?,?,?,?)",
            (now(), kind, ref, json.dumps(detail, ensure_ascii=False)),
        )


@app.exception_handler(RequestValidationError)
async def invalid(req, exc):
    record("invalid", req.url.path, str(exc)[:400])
    return await request_validation_exception_handler(req, exc)


def require(ok, detail="未找到任务或样本", code=404):
    if not ok:
        record("error", code, detail)
        raise HTTPException(code, detail)


def read(p):
    return json.loads(p.read_text("utf8"))


def folder(t):
    require(re.fullmatch("[a-f0-9]{12}", t) and (E / t / "run.json").exists())
    return E / t


def results(t):
    p = folder(t) / "predictions.jsonl"
    return (
        [json.loads(s) for s in p.read_text("utf8").splitlines()] if p.exists() else []
    )


def one(t, c):
    r = next((a for a in results(t) if a["case_id"] == c), None)
    require(r)
    return r


@app.get("/api/catalog")
def catalog():
    out = {}
    for d, c in cfg.items():
        if not (D / (d + ".json")).exists():
            continue
        data = cases(d)
        labels = (
            Counter(str(k[4]) for a in data for k in a["ground_truth"].get("boxes", []))
            if d == "D01"
            else Counter(a["ground_truth"]["type"] for a in data)
        )
        out[d] = dict(
            selection=hashlib.sha256(
                "|".join(a["case_id"] for a in golden(d)).encode()
            ).hexdigest(),
            **c,
            total=len(data),
            labels=labels,
            splits=Counter(a["split"] for a in data),
            ready=(Path("models") / c["file"]).exists(),
            size=len(golden(d))
        )
    runs = []
    for f in E.glob("*/run.json"):
        try:
            runs.append(read(f))
        except (ValueError, OSError):
            pass
    with db() as con:
        reviews = {
            c: json.loads(v)
            for c, v in con.execute(
                "select ref,detail from events where kind='review' order by rowid"
            )
        }
    queue = G / "review/sample20.json"
    return dict(
        queue=read(queue) if queue.exists() else [],
        data=out,
        runs=sorted(runs, key=lambda r: r["started"], reverse=True),
        reviews=reviews,
    )


class Task(BaseModel):
    dataset_id: str
    model_version: str
    case_id: Optional[str] = None
    threshold: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)


def worker(d, items, t, tid):
    with lock:
        meta = run(d, items, t, tid)
        record(meta["status"], tid, meta)


@app.post("/api/tasks", status_code=202)
def create(req: Task, bg: BackgroundTasks):
    d = req.dataset_id
    require(d in cfg and (D / (d + ".json")).exists(), "数据集不可用")
    require(
        req.model_version == "v0.2.0" and (Path("models") / cfg[d]["file"]).exists(),
        "模型版本不存在",
    )
    if d in ["D01", "D03"] and req.threshold is not None:
        require((0.001 if d == "D01" else 0) <= req.threshold <= 1, "阈值越界", 422)
    items = [r for r in golden(d) if req.case_id is None or r["case_id"] == req.case_id]
    require(items)
    tid = uuid.uuid4().hex[:12]
    dump(
        E / tid / "run.json",
        dict(
            task_id=tid,
            started=now(),
            dataset_id=d,
            status="queued",
            requested=len(items),
        ),
    )
    record("queued", tid, req.model_dump())
    bg.add_task(worker, d, items, req.threshold, tid)
    return {"task_id": tid}


@app.get("/api/tasks/{t}")
def task(t):
    meta = read(folder(t) / "run.json")
    return dict(
        **meta,
        items=(
            [
                {
                    k: r.get(k)
                    for k in [
                        "case_id",
                        "score",
                        "pred",
                        "error",
                        "scenario",
                        "condition",
                        "expected_output",
                    ]
                }
                for r in results(t)
            ]
            if meta["status"] in ["partial", "completed"]
            else []
        )
    )


@app.get("/api/tasks/{t}/case/{c}")
def case(t, c):
    return one(t, c)


@app.get("/api/tasks/{t}/report")
def export(t):
    return FileResponse(folder(t) / "run.json", filename=t + ".json")


@app.get("/api/tasks/{t}/replay")
def replay(t):
    return metrics(results(t))


@app.get("/api/evidence/{t}/{c}/{view}")
def evidence(t, c, view: Literal["raw", "gt", "pred", "wav"]):
    r = one(t, c)
    if view == "wav":
        require(r["dataset_id"] in ("D04", "D05"))
        return FileResponse(r["input_path"], media_type="audio/wav")
    return Response(
        cv2.imencode(".png", image(r, view))[1].tobytes(), media_type="image/png"
    )


class Review(BaseModel):
    reviewer: str = Field(min_length=1, max_length=60)
    verdict: Literal["已核验", "需修订"]
    note: str = Field(min_length=1, max_length=1500)


@app.post("/api/tasks/{t}/review/{c}")
def review(t, c, v: Review):
    r = one(t, c)
    require(v.reviewer.strip() and v.note.strip(), "请填写复核人和意见", 422)
    record(
        "review", c, dict(**v.model_dump(), time=now(), task=t, truth=r["ground_truth"])
    )
    return {"saved": True}


@app.get("/api/reviews")
def history():
    with db() as con:
        return [
            dict(case_id=c, **json.loads(v))
            for c, v in con.execute(
                "select ref,detail from events where kind='review' order by rowid"
            )
        ]


@app.get("/api/review.csv")
def csv_review():
    import io

    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["case_id", "time", "reviewer", "verdict", "note", "task", "truth"])
    for r in history():
        writer.writerow(
            [
                (
                    "'" + str(r[k])
                    if str(r[k]).lstrip().startswith(("=", "+", "-", "@"))
                    else str(r[k])
                )
                for k in [
                    "case_id",
                    "time",
                    "reviewer",
                    "verdict",
                    "note",
                    "task",
                    "truth",
                ]
            ]
        )
    return Response(
        out.getvalue().encode("utf-8-sig"),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=human_review.csv"},
    )


@app.get("/api/delivery/{kind}")
def delivery(kind: Literal["report", "demo", "tests"]):
    p = (
        Path("reports")
        / dict(
            report="local/report.html", demo="demo/demo.mp4", tests="local/tests.json"
        )[kind]
    )
    require(p.exists(), "报告尚未生成")
    return FileResponse(p)


app.mount("/", StaticFiles(directory="web", html=True))
