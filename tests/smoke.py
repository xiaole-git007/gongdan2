from src.api import *
from fastapi.testclient import TestClient

client = TestClient(app)
d = "D03"
r = client.get("/api/catalog")
assert r.status_code == 200 and len(r.json()["data"]) == 5
assert client.get("/").status_code == client.get("/vue.js").status_code == 200
t = client.post(
    "/api/tasks",
    json=dict(dataset_id=d, model_version="v0.2.0", case_id=golden(d)[0]["case_id"]),
).json()["task_id"]
meta = task(t)
assert meta["status"] == "completed" and meta["success"] == 1
print(
    json.dumps(dict(time=now(), clone_inference=t, model_sha=meta["sha256"], success=1))
)
