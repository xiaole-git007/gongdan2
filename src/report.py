"""Freeze the five runs, collect evidence and render the local defense report."""

from src.api import *
from html import escape
import platform, shutil, base64

R = Path("reports/local")
R.mkdir(exist_ok=True, parents=True)


def freeze_runs():
    c = catalog()
    p = R / "baseline.json"
    if p.exists():
        return read(p)
    runs = {}
    for d in cfg:
        runs[d] = next(
            m
            for m in reversed(c["runs"])
            if m["dataset_id"] == d
            and m["status"] == "completed"
            and m.get("selection_sha256") == c["data"][d]["selection"]
        )
        assert runs[d]["metrics"] == metrics(results(runs[d]["task_id"]))
    dump(p, runs)
    return runs


def quality():
    source = rows()
    data = catalog()["data"]
    for d, a in data.items():
        pool = cases(d)
        a["original"] = Counter(i["v1"] for i in source if i["dataset"] == d)
        a["scenarios"] = Counter(i["scenario"] for i in golden(d))
        a["near"] = (
            sum(i["correlation"] >= 0.995 for i in read(D / (d + "-neighbors.json")))
            if d <= "D03"
            else None
        )
        keys = {}
        overlap = []
        for x in pool:
            s = x["split"]
            if s == "exclude":
                continue
            digest = x.get("sha") or checksum(x["input_path"])
            if keys.setdefault(digest, s) != s:
                overlap.append(x["case_id"])
        a.update(cross_split=overlap, unique=len(keys))
    dump(R / "quality.json", data)
    return data


def table(head, rows):
    return (
        "<table><tr>"
        + "".join("<th>" + escape(str(x)) + "</th>" for x in head)
        + "</tr>"
        + "".join(
            "<tr>" + "".join("<td>" + escape(str(x)) + "</td>" for x in row) + "</tr>"
            for row in rows
        )
        + "</table>"
    )


def pairs(obj):
    return "　".join(
        f"{k} {v:.4f}" if type(v) == float else f"{k} {v}" for k, v in obj.items()
    )


def analyze(d, meta):
    t = meta["task_id"]
    items = results(t)
    bad = [x for x in items if x["error"]]
    if d == "D01":
        stats = []
        for threshold in [0.1, 0.25, 0.5]:
            a = metrics([dict(x, threshold=threshold) for x in items])
            stats.append([threshold, a["TP"], a["FP"], a["FN"], round(a["F1"], 4)])
        extra = table(["阈值", "TP", "FP", "FN", "F1"], stats)
        ref = [r for r in items if not r["ground_truth"]["boxes"]]
        extra += f"<p>20 张模板对照有 {sum(bool(x['matches']) for x in ref)} 张出现误报。模板预期无框仍待人工核验。只计 120 张源标注图的 mAP50 为 {metrics(items[:120])['mAP50']:.4f}。阈值对照仅用于事后解释，未用它重新选定基线。</p>"
        groups = [lambda r: r["miss"], lambda r: any(b["gt"] < 0 for b in r["matches"])]
    else:
        counts = Counter(x["error"] or "匹配" for x in items)
        extra = "<p>" + pairs(counts) + "</p>"
        groups = [lambda r: r["error"] == "漏检", lambda r: r["error"] == "误报"]
        if d == "D02":
            groups.insert(0, lambda r: r["error"] == "定位偏差")
            extra += "<p>图像判异常且二值掩膜 IoU 低于 0.1 记作定位偏差。热图按单图峰值着色，面积按固定像素阈值计算。</p>"
        if d in ("D04", "D05"):
            by = []
            for k in sorted({a["condition"] for a in items}):
                part = [a for a in items if a["condition"] == k]
                z = metrics(part)
                by.append(
                    [
                        k,
                        len(part),
                        round(z["AUROC"], 4),
                        round(z["AUPRC"], 4),
                        round(z["recall"], 4),
                        sum(r["error"] == "误报" for r in part),
                        sum(r["error"] == "漏检" for r in part),
                    ]
                )
            extra += table(
                ["工况", "样本", "AUROC", "AUPRC", "召回", "误报", "漏检"], by
            )
        if d == "D05":
            m = meta["metrics"]
            extra += f"<p>目标域相对源域 AUROC 变化 {m['target AUROC']-m['source AUROC']:+.4f}。该差值仅描述本次分层样本，不能单独证明噪声是成因。</p>"
    folder = R / d
    folder.mkdir(exist_ok=True)
    evidence = []
    for fn in groups:
        r = next((r for r in bad if fn(r)), None)
        if not r:
            continue
        cid = r["case_id"]
        if cid in evidence:
            continue
        evidence.append(cid)
        out = folder / cid
        out.mkdir(exist_ok=True)
        dump(out / "case.json", r)
        extra += f"<h3>{cid}　{r['error']}</h3>"
        extra += f"<p>{escape(r['source'])}　分数 {r['score']:.5f}　阈值 {r['threshold']:.5f}　预期 {r['expected_output']['y']}　预测 {r['pred']}</p>"
        if d == "D01":
            extra += (
                f"<p>标注 {len(r['ground_truth']['boxes'])} 框，输出 {len(r['matches'])} 框。匹配 IoU　"
                + " / ".join(f"{b['iou']:.3f}" for b in r["matches"])
                + "</p>"
            )
        if d == "D02":
            extra += f"<p>像素阈值 {r['pixel_threshold']:.5f}　Mask IoU {r['mask_iou']:.4f}</p>"
        extra += '<div class="grid">'
        for view in ["raw", "gt", "pred"] if d < "D04" else ["raw", "pred"]:
            x = image(r, view)
            cv2.imwrite(str(out / (view + ".png")), x)
            data = base64.b64encode(cv2.imencode(".jpg", x)[1]).decode()
            extra += f'<img src="data:image/jpeg;base64,{data}">'
        extra += "</div>"
        if d >= "D04":
            shutil.copy(r["input_path"], out / "sample.wav")
            extra += f'<audio controls src="data:audio/wav;base64,{base64.b64encode(Path(r["input_path"]).read_bytes()).decode()}"></audio>'
        extra += f"<p>复核建议　{r['hypothesis']} 下一轮保留该样本作回归对照，按数据、标注、模型与阈值逐项排查。</p>"
    return extra


def render():
    runs = freeze_runs()
    qa = quality()
    tests = read(R / "tests.json")
    n = sum(x["status"] == "PASS" for x in tests)
    doc = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>工单 02 · 验证报告</title>
<style>body{max-width:1090px;margin:3em auto;padding:0 4%;font:16px/1.8 'Segoe UI','Microsoft YaHei';color:#1c3451}h1,h2{color:#1947a3}h2{border-top:2px solid #dae4fa;padding-top:18px;margin-top:38px}table{width:100%;border-collapse:collapse;font-size:14px}th,td{border:1px solid #d4dce9;text-align:left;padding:8px;overflow-wrap:anywhere}th{background:#edf4ff}p{overflow-wrap:anywhere}.grid{display:flex;gap:1%}img{width:32%;object-fit:contain;background:#101e30;flex:1;min-width:0}article{background:#f1f6ff;border-left:4px solid #3367ed;padding:16px}audio{margin-top:10px}@media print{h2,h3{break-after:avoid}.grid,tr{break-inside:avoid}}</style>
工单 02　/　工业产品智能质检系统　/　MVP 1.0
<h1>五组基线验证与问题样本追溯</h1>"""
    queue = read(G / "review/sample20.json")
    doc += f"<article>实测 {sum(m['success'] for m in runs.values())} 条，自动检查 {n}/26 通过。首轮人工抽检队列 {len(queue)} 条。尚需完成正式标签核验、人工代码检查和归因复核。下列结果仅代表当前候选集。</article>"
    doc += table(
        ["数据集", "模型", "任务 ID", "样本", "主指标", "召回", "问题样本"],
        [
            [
                d,
                m["model"],
                m["task_id"],
                m["success"],
                k + " %.4f" % m["metrics"][k],
                round(m["metrics"]["recall"], 4),
                m["badcases"],
            ]
            for d, m in runs.items()
            for k in [{"D01": "mAP50", "D03": "accuracy"}.get(d, "AUROC")]
        ],
    )
    doc += "<h2>01　数据质量与抽样</h2><p>原始包保留在 datasets/raw。视觉样本逐文件核摘要并解码，音频全量校验 CRC、通道、16 kHz 采样率和 10 秒长度。划分沿用工单 01。D03 原训练数据中与测试集重复的 64 条已排除。下表为候选筛选之前的入库数量。近似项按 40 × 40 灰度相关系数 ≥ 0.995 筛查，属于风险提示。音频查首通道精确重复。</p>"
    doc += table(
        [
            "数据集",
            "入库划分",
            "标签分布（PCB 按框）",
            "跨集合重复",
            "近似项",
            "候选场景",
        ],
        [
            [
                d,
                pairs(a["splits"]),
                pairs(a["labels"]),
                len(a["cross_split"]),
                a["near"] if a["near"] is not None else "—",
                pairs(a["scenarios"]),
            ]
            for d, a in qa.items()
        ],
    )
    doc += "<p>按随机种子 42 抽取。D01 隔离训练和验证涉及的 group，120 张缺陷图加 20 张模板。D02、D03 排除近似风险后，螺丝用剩余测试图，铸件正负各 80 张。D04 按设备和标签等额取样，均有 0 dB 背景（GT13）。D05 以域、区段、标签分层。GT09、GT10 和 GT14 的缺陷强弱需要人工确认，NG 与异常标签不能证明严重度。抽样比例不代表现场缺陷率。</p>"
    doc += "<h2>02　实测与错误分析</h2><p>标注与预测分别由原始索引和模型输出生成。绿色为参考区域，橙框为预测，音频展示波形和 Mel 频谱。类别 1–6 依次为断路、短路、鼠咬、毛刺、残铜、针孔。图像与声音的 1 代表异常，0 代表正常。PCB 按框匹配，单图出现错误框即可计为问题样本。</p>"
    for d, m in runs.items():
        doc += (
            f"<h2>{d}　{m['model']}　{m['model_version']}</h2><p>{m['params']}　阈值 {m['threshold']:.6f}　{m['seconds']} 秒　{m['started']}</p><p>模型 SHA-256　{m['sha256']}</p><article>{pairs(m['metrics'])}</article>"
            + analyze(d, m)
        )
    doc += "<h2>03　测试与交付</h2>" + table(
        ["编号", "检查", "状态", "执行时间"],
        [[x["id"], x["title"], x["status"], x["started"]] for x in tests],
    )
    doc += "<p>详见 reports/local/tests.json。TC05、06、26 为隔离的故障注入。实验按 ID 查 experiments 下的 run.json、predictions.jsonl 和 badcases 对应记录。人工意见由工作台写入本地数据库，可导出 CSV。</p><h2>04　答辩演示顺序</h2><ol><li>打开数据管理说明去重和独立划分，进入模型验证展示单条、整批及错误对照。</li><li>在评测分析复算指标并导出报告。解释图像级判定与区域重叠的区别，展示跨域对照。</li><li>选一条失败记录，对照原始文件、标注、参数和预测。工单 03 在验证集校准阈值，比较小目标分辨率、多尺度特征及分设备校准，冻结后再盲测。</li></ol></html>"
    (R / "report.html").write_text(doc, "utf8")


if __name__ == "__main__":
    if "freeze" in sys.argv:
        freeze_runs()
    else:
        render()
