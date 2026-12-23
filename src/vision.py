import cv2, torch, numpy as np
from torchvision.models import resnet18
from src.prepare import *
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(2)
cv2.setNumThreads(1)


def net():
    m = resnet18()
    m.load_state_dict(
        torch.load("models/resnet18.pth", map_location="cpu", weights_only=True)
    )
    return m.eval().to(device)


def batch(items):
    for i in range(0, len(items), 24):
        yield items[i : i + 24]


def images(items):
    x = np.stack(
        [
            cv2.resize(
                cv2.imread(r["input_path"]), (224, 224), interpolation=cv2.INTER_AREA
            )[:, :, ::-1]
            for r in items
        ]
    )
    a = (x.astype("float32") / 255 - np.float32([0.485, 0.456, 0.406])) / np.float32(
        [0.229, 0.224, 0.225]
    )
    return torch.tensor(a, device=device).permute(0, 3, 1, 2)


@torch.no_grad()
def embeddings(m, items, patch=False):
    x = images(items)
    x = m.layer2(m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(x))))))
    y = m.layer3(x)
    if not patch:
        return m.avgpool(m.layer4(y)).flatten(1).cpu().numpy()
    features = torch.cat(
        [
            F.avg_pool2d(x, 3, 1, 1),
            F.interpolate(
                F.avg_pool2d(y, 3, 1, 1),
                scale_factor=2,
                mode="bilinear",
                align_corners=False,
            ),
        ],
        1,
    )
    return F.normalize(features, dim=1).permute(0, 2, 3, 1).reshape(-1, 384)


def maps(m, bank, items):
    feats = embeddings(m, items, True)
    dist = torch.cat(
        [(2 - 2 * (x @ bank.T).amax(1)).clamp(min=0).sqrt() for x in feats.split(1024)]
    )
    return np.stack(
        [
            cv2.GaussianBlur(cv2.resize(a, (128, 128)), (9, 9), 2)
            for a in dist.view(-1, 28, 28).cpu().numpy()
        ]
    )


def train():
    torch.manual_seed(42)
    m = net()
    train = [r for r in cases("D02") if r["split"] == "train"]
    val = [r for r in cases("D02") if r["split"] == "val"]
    proto = torch.cat([embeddings(m, b, True) for b in batch(train)])
    bank = proto[torch.randperm(len(proto))[:10000]].contiguous()
    heat = np.concatenate([maps(m, bank, b) for b in batch(val)])
    np.savez(
        "models/D02.npz",
        bank=bank.cpu().numpy(),
        threshold=np.quantile(heat.max((1, 2)), 0.95),
        pixel=np.quantile(heat, 0.995),
    )
    print("D02", len(train), len(val), flush=True)
    train = [r for r in cases("D03") if r["split"] == "train"]
    X = np.concatenate([embeddings(m, b) for b in batch(train)])
    y = [i["ground_truth"]["y"] for i in train]
    clf = LogisticRegression(C=0.5, max_iter=1500, random_state=42).fit(X, y)
    np.savez("models/D03.npz", w=clf.coef_[0], bias=clf.intercept_[0], threshold=0.5)
    print("D03", len(train))


if __name__ == "__main__":
    train()
