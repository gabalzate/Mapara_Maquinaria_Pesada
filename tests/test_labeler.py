import json
import shutil
import subprocess
import threading
import urllib.error
import urllib.request

import pytest
from PIL import Image

from maquinaria_amarilla.labeler import STATIC, make_server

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


def post(url, payload, headers=None):
    data = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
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


@pytest.mark.parametrize(
    "headers,status",
    [
        ({"Content-Type": "text/plain"}, 415),
        ({"Origin": "http://evil.example"}, 403),
        ({"Origin": "http://127.0.0.1:1"}, 403),
        ({"Sec-Fetch-Site": "cross-site"}, 403),
        ({"Sec-Fetch-Site": "same-site"}, 403),
    ],
)
def test_cross_origin_or_non_json_rejected_and_file_unchanged(server, headers, status):
    _, base, tmp = server
    assert post(base + "/api/label", {"id": "c1", "label": "maquina"})[0] == 200
    before = (tmp / "labels.json").read_bytes()
    assert post(base + "/api/label", {"id": "c1", "label": "otro"}, headers)[0] == status
    assert (tmp / "labels.json").read_bytes() == before


def test_same_origin_and_no_origin_accepted(server):
    srv, base, tmp = server
    port = srv.server_address[1]
    same = {"Origin": base, "Sec-Fetch-Site": "same-origin", "Content-Type": "application/json; charset=utf-8"}
    assert post(base + "/api/label", {"id": "c1", "label": "camion"}, same)[0] == 200
    assert post(base + "/api/label", {"id": "c2", "label": "bus"}, {"Origin": f"http://localhost:{port}"})[0] == 200
    assert post(base + "/api/label", {"id": "c1", "label": "otro"})[0] == 200
    labels = json.loads((tmp / "labels.json").read_text())
    assert labels["c1"]["label"] == "otro" and labels["c2"]["label"] == "bus"


def test_page_loads_saver_and_posts_json(server):
    _, base, _ = server
    page = get(base + "/")[1].decode()
    assert '<script id="saver">' in page
    assert '"Content-Type": "application/json"' in page


SAVER_JS = """
const { createSaver } = require(%s);
const log = [];
const wait = ms => new Promise(r => setTimeout(r, ms));
(async () => {
  const out = {};
  // delayed first call, fast second call: run in order, final = second selection
  let server = null;
  let s = createSaver(async (id, label) => {
    log.push("start:" + label);
    await wait(label === "bus" ? 50 : 1);
    server = label;
    log.push("end:" + label);
  });
  let it = { id: "c1", label: null, reviewed: false };
  await Promise.all([s.save(it, "bus"), s.save(it, "otro")]);
  out.order = log.slice();
  out.ordered = { shown: it.label, server };
  // first call fails after a newer selection: newer stays displayed
  s = createSaver(async (id, label) => { await wait(5); if (label === "bus") throw new Error("x"); });
  it = { id: "c1", label: "camion", reviewed: true };
  const res = await Promise.all([s.save(it, "bus"), s.save(it, "otro")]);
  out.olderFail = { shown: it.label, first: res[0].ok, second: res[1].ok };
  // single failing call: roll back to confirmed
  s = createSaver(async () => { throw new Error("x"); });
  it = { id: "c2", label: "camion", reviewed: true };
  const r = await s.save(it, "bus");
  out.single = { shown: it.label, reviewed: it.reviewed, ok: r.ok, rolledBack: r.rolledBack };
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_saver_serializes_and_rolls_back_only_latest(tmp_path):
    html = (STATIC / "index.html").read_text()
    js = html.split('<script id="saver">', 1)[1].split("</script>", 1)[0]
    saver_file = tmp_path / "saver.js"
    saver_file.write_text(js)
    code = SAVER_JS % json.dumps(str(saver_file))
    proc = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["order"] == ["start:bus", "end:bus", "start:otro", "end:otro"]
    assert out["ordered"] == {"shown": "otro", "server": "otro"}
    assert out["olderFail"] == {"shown": "otro", "first": False, "second": True}
    assert out["single"] == {"shown": "camion", "reviewed": True, "ok": False, "rolledBack": True}


def test_path_traversal_returns_404(server):
    _, base, _ = server
    assert get(base + "/crops/../index.csv")[0] == 404
    assert get(base + "/crops/..%2Findex.csv")[0] == 404
    assert get(base + "/crops/%2E%2E/index.csv")[0] == 404
    assert get(base + "/crops/missing.jpg")[0] == 404
