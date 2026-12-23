from src.prepare import *
import numpy as np
import wave, io


def mel(x):
    frames = np.lib.stride_tricks.sliding_window_view(x, 512)[::320]
    power = np.abs(np.fft.rfft(frames * np.hanning(512), axis=1)) ** 2
    bins = 700 * (np.exp(np.linspace(0, np.log(1 + 8000 / 700), 66)) - 1)
    freqs = np.arange(257) * 16000 / 512
    tri = np.diff(bins)
    w = np.maximum(
        0,
        np.minimum(
            (freqs - bins[:-2, None]) / tri[:-1, None],
            (bins[2:, None] - freqs) / tri[1:, None],
        ),
    )
    return np.log(1e-8 + w @ power.T).astype("float32")


def parse(b):
    with wave.open(io.BytesIO(b)) as a:
        n = a.getnchannels()
        if (
            a.getframerate() != 16000
            or a.getsampwidth() != 2
            or a.getnframes() != 160000
        ):
            raise ValueError("WAV format")
        x = np.frombuffer(a.readframes(160000), "<i2").reshape(160000, n)[:, 0].copy()
    return x, n


def ingest(d):
    k = "pump" if d == "D04" else "due"
    p = raw / (k + ".zip")
    target = D / d
    target.mkdir(exist_ok=True)
    meta = []
    seen = {}
    errors = []
    with zipfile.ZipFile(p) as z:
        files = {r["path"]: r for r in rows() if r["dataset"] == d}
        assert set(files) == {i for i in z.namelist() if i.endswith(".wav")}
        for j, f in enumerate(sorted(files)):
            r = files[f]
            s = r["v1"]
            uid = d + "_" + str(j).zfill(5)
            try:
                assert (
                    r["size_or_crc_and_pair_digest"] == "CRC32 %08x" % z.getinfo(f).CRC
                )
                x, n = parse(z.read(f))
                assert n == (8 if d == "D04" else 1)
                sha = hashlib.sha256(x.tobytes()).hexdigest()
                label = r["label"].split("/")
                y = int(label[-1] in ["anomaly", "abnormal"])
                audio = target / (uid + ".wav")
                with wave.open(str(audio), "wb") as a:
                    a.setparams((1, 2, 16000, 0, "NONE", ""))
                    a.writeframes(x.tobytes())
                spec = mel(x.astype("float32") / 32768)
                np.save(audio.with_suffix(".npy"), spec)
                meta.append(
                    dict(
                        case_id=uid,
                        dataset_id=d,
                        split=s,
                        input_path=audio.as_posix(),
                        source=f,
                        condition="/".join(label[:-1]),
                        channels=n,
                        sha=sha,
                        ground_truth={"y": y, "type": label[-1]},
                    )
                )
                if j % 500 == 0:
                    print(d, j, flush=True)
            except Exception as e:
                errors.append([f, repr(e)])
    dump(target / "errors.json", errors)
    if errors:
        raise ValueError(errors[:2])
    held = {r["sha"] for r in meta if r["split"].endswith("test")}
    for r in meta:
        if r["sha"] in held and not r["split"].endswith("test"):
            r["split"] = "exclude"
    dump(D / (d + ".json"), meta)
    print(d, len(meta), len(meta) - len(set(r["sha"] for r in meta)), flush=True)


if __name__ == "__main__":
    ingest(sys.argv[1])
