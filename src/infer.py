import time, uuid, traceback
from datetime import datetime
from functools import lru_cache
from src.golden import *
from src.metrics import mask, match, metrics, iou
from src.vision import *
from src.sound import spec, score, network
from scipy.special import expit

cfg = json.loads(Path("configs/models.json").read_text("utf8"))


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def checksum(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@lru_cache(None)
def model(d):
    c = cfg[d]
    path = Path("models") / c["file"]
    if d == "D01":
        from ultralytics import YOLO

        return YOLO(str(path)), {}, c["threshold"]
    if d in ["D02", "D03"]:
        w = dict(np.load(path))
        if d == "D02":
            w["bank"] = torch.tensor(w["bank"], device=device)
        return net(), w, float(w["threshold"])
    w = torch.load(path, map_location=device, weights_only=True)
    m = network()
    m.load_state_dict(w["model"])
    return m.eval(), w, w["threshold"]


def diagnose(r):
    d = r["dataset_id"]
    g = r["ground_truth"]
    if d == "D01":
        pairs, miss = match(
            g["boxes"], [b for b in r["boxes"] if b[5] >= r["threshold"]]
        )
        r["matches"] = [dict(box=b, iou=v, gt=j) for b, v, j in pairs]
        r["miss"] = miss
        fp = sum(j < 0 for _, _, j in pairs)
        if fp or miss:
            wrong = sum(
                any(iou(b, a) > 0.5 and b[4] != a[4] for a in g["boxes"])
                for b, _, j in pairs
                if j < 0
            )
            return (
                f"漏检 {len(miss)} · 误检 {fp} · 异类重叠 {wrong}",
                "核对小框、相邻纹理及相似类，固定权重扫描阈值，比较分尺寸召回。",
            )
    elif r["pred"] != g["y"]:
        return ("漏检" if g["y"] else "误报"), {
            "D02": "核对光照、正常库覆盖与图像阈值。",
            "D03": "对照相近纹理与标签，验证增强同源性和局部缺陷尺度。",
        }.get(d, "对照同设备正常谱图，按域、设备与背景强度复测。仅凭异常分数不能确定噪声原因。")
    elif d == "D02" and g["y"] and r["mask_iou"] < 0.1:
        return "定位偏差", "检查小区域在下采样后的面积变化，比较多尺度特征和像素阈值。"
    return "", ""


@torch.no_grad()
def predict(d, items, folder, threshold):
    m, w, default = model(d)
    t = default if threshold is None else threshold
    if d == "D01":
        out = m.predict(
            [cv2.imread(a["input_path"]) for a in items],
            imgsz=640,
            conf=0.001,
            iou=0.7,
            device=device,
            verbose=False,
        )
    if d == "D02":
        out = maps(m, w["bank"], items)
    if d == "D03":
        out = expit(embeddings(m, items) @ w["w"] + w["bias"])
    if d in ["D04", "D05"]:
        out = score(m, (spec(items) - w["mu"]) / w["sd"]).cpu().numpy()
    results = []
    for sample, v in zip(items, out):
        r = dict(sample, threshold=t)
        if d == "D01":
            r["boxes"] = [
                [x, y, X, Y, int(k) + 1, q]
                for x, y, X, Y, q, k in v.boxes.data.cpu().tolist()
            ]
            r["score"] = max([b[5] for b in r["boxes"]] or [0])
        elif d == "D02":
            p = folder / (r["case_id"] + ".npy")
            np.save(p, v)
            a = mask(r)
            b = v > w["pixel"]
            r.update(
                heat=p.as_posix(),
                score=float(v.max()),
                pixel_threshold=float(w["pixel"]),
                mask_iou=float((a & b).sum() / max(1, (a | b).sum())),
            )
        else:
            r["score"] = float(v)
        r["pred"] = int(r["score"] >= t)
        r["error"], r["hypothesis"] = diagnose(r)
        results.append(r)
    return results


def run(d, items, threshold=None, tid=None):
    tid = tid or uuid.uuid4().hex[:12]
    folder = Path("experiments") / tid
    folder.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    c = cfg[d]
    meta = dict(
        task_id=tid,
        dataset_id=d,
        started=now(),
        requested=len(items),
        model=c["name"],
        model_version="v0.2.0",
        dataset_version="v1.0",
        params=c["params"],
        status="running",
    )
    meta["selection_sha256"] = hashlib.sha256(
        "|".join(r["case_id"] for r in items).encode()
    ).hexdigest()
    if d in ("D02", "D03"):
        meta["backbone_sha256"] = checksum("models/resnet18.pth")

    def save():
        dump(folder / "run.json", meta)

    save()
    res = []
    failed = []
    try:
        meta["sha256"] = checksum(Path("models") / c["file"])
        for i in range(0, len(items), 8):
            b = items[i : i + 8]
            try:
                res.extend(predict(d, b, folder, threshold))
            except Exception:
                for sample in b:
                    try:
                        res.extend(predict(d, [sample], folder, threshold))
                    except Exception as e:
                        failed.append([sample["case_id"], repr(e)])
        for r in res:
            r.update(task_id=tid, model_version=meta["model_version"])
        (folder / "predictions.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in res), "utf8"
        )
        bad = [r for r in res if r["error"]]
        dump(Path("badcases") / (tid + ".json"), bad)
        meta.update(
            status="completed" if not failed else "partial" if res else "failed",
            threshold=res[0]["threshold"] if res else threshold,
            success=len(res),
            failures=failed,
            badcases=len(bad),
            metrics=metrics(res),
        )
    except Exception:
        meta.update(status="failed", exception=traceback.format_exc(), failures=failed)
    meta.update(ended=now(), seconds=round(time.perf_counter() - start, 3))
    save()
    print(
        d,
        tid,
        meta["status"],
        meta.get("metrics"),
        str(meta.get("exception", ""))[-300:],
        flush=True,
    )
    return meta


if __name__ == "__main__":
    for d in sys.argv[1:]:
        run(d, golden(d))
