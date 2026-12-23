from pathlib import Path
from ultralytics import YOLO
import shutil, yaml, torch

if __name__ == "__main__":
    cfg = dict(
        path=Path("datasets/D01").resolve().as_posix(),
        train="images/train",
        val="images/val",
        names=["open", "short", "mousebite", "spur", "copper", "pin-hole"],
    )
    Path("outputs/pcb.yaml").write_text(yaml.safe_dump(cfg))
    model = YOLO("models/yolo11n.pt")
    model.train(
        data=str(Path("outputs/pcb.yaml").resolve()),
        imgsz=640,
        epochs=18,
        batch=12,
        workers=0,
        device=0 if torch.cuda.is_available() else "cpu",
        seed=42,
        plots=False,
        project=str(Path("outputs").resolve()),
        name="pcb",
        exist_ok=True,
        amp=False,
        cache=False,
        optimizer="AdamW",
        lr0=0.001,
        close_mosaic=4,
        verbose=False,
    )
    shutil.copy(model.trainer.best, "models/pcb.pt")
