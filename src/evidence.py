from src.metrics import *
import wave


def image(r, view):
    p = r["input_path"]
    if r["dataset_id"] in ("D04", "D05"):
        if view == "pred":
            a = np.load(Path(p).with_suffix(".npy"))
            return cv2.applyColorMap(
                cv2.resize(
                    np.clip((a[::-1] + 12) * 11, 0, 255).astype("uint8"), (880, 350)
                ),
                cv2.COLORMAP_INFERNO,
            )
        with wave.open(p) as w:
            x = (
                np.frombuffer(w.readframes(w.getnframes()), "<i2")
                .astype(float)
                .reshape(800, -1)
            )
        out = np.full((350, 800, 3), (248, 245, 242), np.uint8)
        x = x / max(1, np.abs(x).max()) * 162
        for i in range(len(x)):
            cv2.line(
                out,
                (i, 175 - int(x[i].max())),
                (i, 175 - int(x[i].min())),
                (214, 105, 32),
                1,
            )
        return out
    a = cv2.imread(p)
    g = r["ground_truth"]
    if view == "raw":
        return a
    if r["dataset_id"] == "D01":
        for b in (
            g["boxes"]
            if view == "gt"
            else [b for b in r["boxes"] if b[5] >= r["threshold"]]
        ):
            x, y, X, Y = map(int, b[:4])
            c = (62, 202, 64) if view == "gt" else (18, 136, 255)
            cv2.rectangle(a, (x, y), (X, Y), c, 2)
            cv2.putText(
                a,
                str(b[4]) + (" %.2f" % b[5] if len(b) > 5 else ""),
                (x, max(14, y - 4)),
                0,
                0.47,
                c,
                2,
            )
    elif r["dataset_id"] == "D02":
        if view == "gt":
            if "mask" in g:
                a[cv2.imread(g["mask"], 0).squeeze() > 0] = (55, 230, 44)
        else:
            h = np.load(r["heat"])
            col = cv2.applyColorMap(
                cv2.resize(
                    (h / max(h.max(), 1e-8) * 255).astype("uint8"), a.shape[:2][::-1]
                ),
                cv2.COLORMAP_JET,
            )
            a = cv2.addWeighted(a, 0.43, col, 0.57, 0)
    return a
