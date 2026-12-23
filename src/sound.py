from src.vision import device, batch
from src.prepare import *
import numpy as np, torch
from torch import nn


def network():
    return nn.Sequential(
        nn.Conv2d(1, 12, 3, 2, 1),
        nn.ReLU(),
        nn.Conv2d(12, 24, 3, 2, 1),
        nn.ReLU(),
        nn.Conv2d(24, 8, 3, 2, 1),
        nn.ReLU(),
        nn.ConvTranspose2d(8, 24, 4, 2, 1),
        nn.ReLU(),
        nn.ConvTranspose2d(24, 12, 4, 2, 1),
        nn.ReLU(),
        nn.ConvTranspose2d(12, 1, 4, 2, 1),
    ).to(device)


def spec(rows):
    return torch.tensor(
        np.stack(
            [np.load(Path(r["input_path"]).with_suffix(".npy"))[:, :496] for r in rows]
        ),
        device=device,
    )[:, None]


def score(net, x):
    return (net(x) - x).square().mean((1, 2, 3))


def train():
    torch.manual_seed(42)
    train = [r for r in cases("D04") if r["split"] == "train"]
    val = [r for r in cases("D04") if r["split"] == "val"]
    assert all(r["ground_truth"]["y"] == 0 for r in train + val)
    x = torch.cat([spec(b) for b in batch(train)])
    mu = x.mean()
    sd = x.std()
    x = (x - mu) / sd
    model = network()
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    for ep in range(8):
        errors = []
        for ids in torch.randperm(len(x)).split(32):
            opt.zero_grad()
            loss = score(model, x[ids]).mean()
            loss.backward()
            opt.step()
            errors.append(loss.item())
        print(ep, np.mean(errors), flush=True)
    model.eval()
    with torch.no_grad():
        v = torch.cat([score(model, (spec(b) - mu) / sd) for b in batch(val)])
    torch.save(
        dict(
            model=model.state_dict(),
            mu=float(mu),
            sd=float(sd),
            threshold=float(torch.quantile(v, 0.95)),
        ),
        "models/sound.pt",
    )


if __name__ == "__main__":
    train()
