from src.golden import *
import cv2


def vector(a):
    x = (
        cv2.resize(
            cv2.imread(a["input_path"], 0), (40, 40), interpolation=cv2.INTER_AREA
        )
        .astype(np.float32)
        .ravel()
    )
    x -= x.mean()
    return x / max(np.linalg.norm(x), 1e-6)


def pairs(d, all_test=False):
    train = [a for a in cases(d) if a["split"] in ["train", "val"]]
    test = [a for a in cases(d) if a["split"] == "test"] if all_test else golden(d)
    corr = np.stack([vector(a) for a in test]) @ np.stack([vector(a) for a in train]).T
    return sorted(
        [
            dict(
                sample=a["case_id"],
                nearest=train[j]["case_id"],
                correlation=float(row[j]),
            )
            for a, row in zip(test, corr)
            for j in [row.argmax()]
        ],
        key=lambda x: -x["correlation"],
    )


if __name__ == "__main__":
    for d in ["D01", "D02", "D03"]:
        p = pairs(d, True)
        dump(D / (d + "-neighbors.json"), p)
        print(d, p[:3], sum(i["correlation"] >= 0.995 for i in p), flush=True)
        dump(Path("reports/local") / (d + "-similarity.json"), p)
