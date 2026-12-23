import hashlib, subprocess, concurrent.futures as cf, time
from pathlib import Path

root = Path("datasets/raw")
root.mkdir(parents=True, exist_ok=True)
targets = {
    "pump": (
        "3384388/files/0_dB_pump.zip",
        7869431302,
        "488748295c3f60b25de07b58fe75b049",
    ),
    "due": (
        "4740355/files/dev_data_pump.zip",
        1077021452,
        "8c7090f0974336404070315a1e1445f4",
    ),
}


def get(job):
    k, i = job
    url, total, _ = targets[k]
    a = i * 32000000
    b = min(total, a + 32000000) - 1
    p = root / f"{k}.{i:04d}"
    if p.exists() and p.stat().st_size == b - a + 1:
        return
    for n in range(4):
        rc = subprocess.call(
            [
                "curl",
                "-fsSL",
                "--max-time",
                "160",
                "--max-filesize",
                "32000000",
                "-r",
                f"{a}-{b}",
                "https://zenodo.org/records/" + url,
                "-o",
                str(p),
            ]
        )
        if not rc and p.stat().st_size == b - a + 1:
            return
        time.sleep(3 * (n + 1))
    raise RuntimeError("rerun to resume " + str(p))


def join(k):
    url, size, md5 = targets[k]
    p = root / (k + ".zip")
    h = hashlib.md5()
    with p.with_suffix(".partial").open("wb") as w:
        for j in range((size + 31999999) // 32000000):
            x = (root / f"{k}.{j:04d}").read_bytes()
            w.write(x)
            h.update(x)
    if h.hexdigest() != md5:
        raise ValueError(k)
    p.with_suffix(".partial").replace(p)
    print(k, "verified", flush=True)


if __name__ == "__main__":
    for k, (_, size, md5) in targets.items():
        p = root / (k + ".zip")
        if p.exists():
            h = hashlib.md5()
            with p.open("rb") as f:
                for b in iter(lambda: f.read(1048576), b""):
                    h.update(b)
            if h.hexdigest() != md5:
                raise ValueError("move corrupt file before retry: " + str(p))
    jobs = [
        (k, i)
        for i in range(246)
        for k in targets
        if i * 32000000 < targets[k][1] and not (root / (k + ".zip")).exists()
    ]
    with cf.ThreadPoolExecutor(8) as pool:
        list(pool.map(get, jobs))
    for k in targets:
        if not (root / (k + ".zip")).exists():
            join(k)
