from pathlib import Path
import hashlib, subprocess

assets = {
    "web/vue.js": (
        "https://cdn.jsdelivr.net/npm/vue@3.5.13/dist/vue.global.prod.js",
        "C459BA7CC8DB65C982589FA5D64C7FF478877E8E5B0FD75683207CEC6A4E89E8",
    ),
    "models/yolo11n.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
        "0EBBC80D4A7680D14987A577CD21342B65ECFD94632BD9A8DA63AE6417644EE1",
    ),
    "models/resnet18.pth": (
        "https://download.pytorch.org/models/resnet18-f37072fd.pth",
        "F37072FD47E89C5E827621C5BAFFA7500819F7896BBACEC160B1A16C560E07EC",
    ),
    "datasets/raw/pcb.zip": (
        "https://codeload.github.com/tangsanli5201/DeepPCB/zip/08e98c4db5922613fb97176eb3d6497d48260cb1",
        "188CE2F58E0D53081EF8559263E34D745AC1D5E2F46E875002F5DE68D8CC43DD",
    ),
    "datasets/raw/cast": (
        "https://www.kaggle.com/api/v1/datasets/download/ravirajsinh45/real-life-industrial-dataset-of-casting-product?datasetVersionNumber=1",
        "A11236976A65D77EDD41FA3F8A2803A583157BD7401EFC5E7EF5532CF3A00437",
    ),
    "datasets/raw/screw.tar.xz": (
        None,
        "0A27A365A21E472D19B9FB48CB8E4002B49FABE083BFF7F4C16FA57D78154F10",
    ),
}
if __name__ == "__main__":
    for path, (url, sha) in assets.items():
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p if p.exists() else p.with_suffix(".part")
        if not p.exists():
            if not url:
                raise FileNotFoundError("see README for " + path)
            subprocess.run(
                ["curl", "-fL", "--retry", "3", url, "-o", str(tmp)], check=True
            )
        if hashlib.sha256(tmp.read_bytes()).hexdigest().upper() != sha:
            raise ValueError("verify package version: " + path)
        if tmp != p:
            tmp.replace(p)
        print("OK", path)
