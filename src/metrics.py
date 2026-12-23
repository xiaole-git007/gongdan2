import numpy as np, json, sys
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
)
import cv2


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return overlap / (
        (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap + 1e-12
    )


def match(gt, pred):
    used = set()
    pairs = []
    for box in sorted(pred, key=lambda b: -b[5]):
        v, j = max(
            [
                (iou(g, box), i)
                for i, g in enumerate(gt)
                if i not in used and g[4] == box[4]
            ]
            or [(0, -1)]
        )
        if v >= 0.5:
            used.add(j)
        pairs.append((box, v, j if v >= 0.5 else -1))
    return pairs, sorted(set(range(len(gt))) - used)


def detection(rows):
    scores = []
    hits = fp = miss = 0
    out = {}
    for k in range(1, 7):
        items = []
        count = 0
        for r in rows:
            g = [b for b in r["ground_truth"]["boxes"] if b[4] == k]
            count += len(g)
            pairs, _ = match(g, [b for b in r["boxes"] if b[4] == k])
            items.extend((b[5], int(j >= 0)) for b, v, j in pairs)
            good = [j for b, v, j in pairs if b[5] >= r["threshold"]]
            tp = sum(j >= 0 for j in good)
            hits += tp
            fp += len(good) - tp
            miss += len(g) - tp
        if count:
            flags = np.array([t for _, t in sorted(items, key=lambda x: -x[0])])
            p = np.cumsum(flags) / np.arange(1, len(flags) + 1)
            ap = float((np.maximum.accumulate(p[::-1])[::-1] * flags).sum() / count)
            scores.append(ap)
            out["AP" + str(k)] = ap
    return dict(
        mAP50=float(np.mean(scores)) if scores else None,
        precision=hits / max(1, hits + fp),
        recall=hits / max(1, hits + miss),
        F1=2 * hits / max(1, 2 * hits + fp + miss),
        TP=hits,
        FP=fp,
        FN=miss,
        **out
    )


def mask(r):
    p = r["ground_truth"].get("mask")
    return (
        cv2.resize(
            cv2.imread(p, 0), (128, 128), interpolation=cv2.INTER_NEAREST
        ).squeeze()
        > 0
        if p
        else np.zeros((128, 128), bool)
    )


def pro(gt, heat):
    # Weight each connected component equally. Collapse ties before integration.
    weights = np.zeros_like(heat, dtype=float)
    for a, w in zip(gt, weights):
        count, idx = cv2.connectedComponents(a.astype("uint8"), connectivity=8)
        sizes = np.bincount(idx.ravel())
        w[a] = 1 / sizes[idx[a]]
    order = np.argsort(-heat.ravel())
    edge = np.r_[np.diff(heat.ravel()[order]) != 0, True]
    fp = np.r_[0, np.cumsum(~gt.ravel()[order])[edge] / (~gt).sum()]
    tp = np.r_[0, np.cumsum(weights.ravel()[order])[edge] / weights.sum()]
    keep = fp <= 0.3
    return float(
        np.trapz(np.r_[tp[keep], np.interp(0.3, fp, tp)], np.r_[fp[keep], 0.3]) / 0.3
    )


def metrics(rows):
    if not rows:
        return {}
    d = rows[0]["dataset_id"]
    if d == "D01":
        return detection(rows)
    y = np.array([r["ground_truth"]["y"] for r in rows])
    s = [r["score"] for r in rows]
    pred = [r["pred"] for r in rows]
    p, r, f, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0
    )
    out = dict(
        accuracy=float(np.mean(y == pred)),
        precision=float(p),
        recall=float(r),
        F1=float(f),
    )
    if len(set(y)) == 2:
        out.update(
            AUROC=float(roc_auc_score(y, s)), AUPRC=float(average_precision_score(y, s))
        )
    if d == "D02":
        gt = np.stack([mask(a) for a in rows])
        heat = np.stack([np.load(a["heat"]) for a in rows])
        if gt.any():
            out["AUPRO"] = pro(gt, heat)
            out["pixel_AUROC"] = float(roc_auc_score(gt.ravel(), heat.ravel()))
    if d == "D05" and len(set(a["condition"] for a in rows)) > 1:
        for dom in ["source", "target"]:
            subset = [a for a in rows if a["condition"].endswith(dom)]
            if subset:
                out.update(
                    {
                        dom + " " + k: v
                        for k, v in metrics(
                            [dict(a, condition=dom) for a in subset]
                        ).items()
                    }
                )
        for c in sorted(set(a["condition"] for a in rows)):
            for k, v in metrics([a for a in rows if a["condition"] == c]).items():
                if k in ("AUROC", "AUPRC", "recall"):
                    out[c + " " + k] = v
    return out


if __name__ == "__main__":
    print(
        json.dumps(
            metrics(
                [
                    json.loads(s)
                    for s in Path(sys.argv[1]).read_text("utf8").splitlines()
                ]
            ),
            indent=2,
        )
    )
