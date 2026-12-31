import json
import threading
import urllib.error
import urllib.request

import pytest
from PIL import Image

from maquinaria_amarilla.labeler import make_server

INDEX = (
    "id,item,imagen,color,score,confianza,area_m2,lon,lat,file\n"
    "c1,item-a,img-a,amarillo,0.91,alta,12.5,-75.1,6.2,c1.jpg\n"
    "c2,item-b,img-b,naranja,0.55,baja,8.0,-74.0,4.6,c2.jpg\n"
)


@pytest.fixture
def server(tmp_path):
    (tmp_path / "index.csv").write_text(INDEX)
    (tmp_path / "prelabels.json").write_text(json.dumps({"c1": {"label": "bus", "note": "techo blanco"}}))
    Image.new("RGB", (224, 224), (230, 200, 20)).save(tmp_path / "c1.jpg", "JPEG")
    srv = make_server(tmp_path, port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    host, port = srv.server_address[:2]
    yield srv, f"http://{host}:{port}", tmp_path
    srv.shutdown()
    srv.server_close()
    thread.join(timeout=5)


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def post(url, payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def test_binds_loopback_only(server):
    srv, _, _ = server
    assert srv.server_address[0] == "127.0.0.1"


def test_items_merge_index_prelabels_and_labels(server):
    _, base, _ = server
    status, body = get(base + "/api/items")
    assert status == 200
    items = {it["id"]: it for it in json.loads(body)}
    assert set(items) == {"c1", "c2"}
    assert items["c1"]["prelabel"] == "bus"
    assert items["c1"]["note"] == "techo blanco"
    assert items["c1"]["label"] is None
    assert items["c1"]["color"] == "amarillo"
    assert items["c1"]["imagen"] == "img-a"
    assert items["c1"]["file"] == "c1.jpg"
    assert items["c2"]["prelabel"] is None


def test_index_page_and_crop_served(server):
    _, base, _ = server
    status, body = get(base + "/")
    assert status == 200
    assert b"revisados" in body
    status, body = get(base + "/crops/c1.jpg")
    assert status == 200
    assert body[:2] == b"\xff\xd8"


def test_valid_label_persists_with_prelabel(server):
    _, base, tmp = server
    status, _ = post(base + "/api/label", {"id": "c1", "label": "maquina"})
    assert status == 200
    status, _ = post(base + "/api/label", {"id": "c2", "label": "otro"})
    assert status == 200
    labels = json.loads((tmp / "labels.json").read_text())
    assert labels == {
        "c1": {"label": "maquina", "reviewed": True, "prelabel": "bus"},
        "c2": {"label": "otro", "reviewed": True, "prelabel": None},
    }
    items = {it["id"]: it for it in json.loads(get(base + "/api/items")[1])}
    assert items["c1"]["label"] == "maquina"
    status, body = get(base + "/api/export")
    assert status == 200
    assert json.loads(body) == labels


def test_label_merge_keeps_existing_ids(server):
    _, base, tmp = server
    (tmp / "labels.json").write_text(json.dumps({"legacy": {"label": "bus", "reviewed": True, "prelabel": None}}))
    assert post(base + "/api/label", {"id": "c1", "label": "camion"})[0] == 200
    labels = json.loads((tmp / "labels.json").read_text())
    assert set(labels) == {"legacy", "c1"}


def test_invalid_label_rejected_and_file_unchanged(server):
    _, base, tmp = server
    assert post(base + "/api/label", {"id": "c1", "label": "maquina"})[0] == 200
    before = (tmp / "labels.json").read_bytes()
    assert post(base + "/api/label", {"id": "c2", "label": "tractor"})[0] == 400
    assert (tmp / "labels.json").read_bytes() == before


def test_unknown_id_rejected(server):
    _, base, tmp = server
    assert post(base + "/api/label", {"id": "nope", "label": "bus"})[0] == 400
    assert not (tmp / "labels.json").exists()


def test_path_traversal_returns_404(server):
    _, base, _ = server
    assert get(base + "/crops/../index.csv")[0] == 404
    assert get(base + "/crops/..%2Findex.csv")[0] == 404
    assert get(base + "/crops/%2E%2E/index.csv")[0] == 404
    assert get(base + "/crops/missing.jpg")[0] == 404
