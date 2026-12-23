from pathlib import Path
import os, threading, time, webbrowser, urllib.request

os.chdir(Path(__file__).parent)
os.environ.update(
    YOLO_CONFIG_DIR=str(Path("outputs/ultra").resolve()),
    YOLO_OFFLINE="true",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
)
url = "http://127.0.0.1:8022/"


def ready():
    try:
        with urllib.request.urlopen(url + "api/catalog", timeout=3) as r:
            return b'"runs"' in r.read()
    except OSError:
        return False


def browse():
    for i in range(60):
        if ready():
            webbrowser.open(url)
            break
        time.sleep(1)


if __name__ == "__main__":
    if ready():
        webbrowser.open(url)
    else:
        import uvicorn

        threading.Thread(target=browse, daemon=True).start()
        uvicorn.run("src.api:app", host="127.0.0.1", port=8022)
