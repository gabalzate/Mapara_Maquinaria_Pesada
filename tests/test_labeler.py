import json
import shutil
from pathlib import Path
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
    local = {"Host": f"localhost:{port}", "Origin": f"http://localhost:{port}"}
    assert post(base + "/api/label", {"id": "c2", "label": "bus"}, local)[0] == 200
    assert post(base + "/api/label", {"id": "c1", "label": "otro"})[0] == 200
    labels = json.loads((tmp / "labels.json").read_text())
    assert labels["c1"]["label"] == "otro" and labels["c2"]["label"] == "bus"


def test_origin_must_match_request_host_and_file_unchanged(server):
    srv, base, tmp = server
    port = srv.server_address[1]
    assert post(base + "/api/label", {"id": "c1", "label": "maquina"})[0] == 200
    before = (tmp / "labels.json").read_bytes()
    # Origin names the other loopback alias than the Host actually requested.
    assert post(base + "/api/label", {"id": "c1", "label": "otro"}, {"Origin": f"http://localhost:{port}"})[0] == 403
    # Foreign Host (DNS rebinding) is rejected even without Origin.
    assert post(base + "/api/label", {"id": "c1", "label": "otro"}, {"Host": f"evil.example:{port}"})[0] == 403
    assert (tmp / "labels.json").read_bytes() == before


def test_export_link_waits_for_pending_saves(server):
    _, base, _ = server
    page = get(base + "/")[1].decode()
    assert 'id="export"' in page and "await saver.idle()" in page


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


E2E_JS = """
const { createSaver } = require(%s);
const base = %s;
const sleep = ms => new Promise(r => setTimeout(r, ms));
let calls = 0;
const saver = createSaver(async (id, label) => {
  if (++calls === 1) await sleep(300);  // first (older) selection is slow
  const r = await fetch(base + "/api/label", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({id, label}),
  });
  if (!r.ok) throw new Error("HTTP " + r.status);
});
(async () => {
  const item = {id: "c1", label: null, reviewed: false};
  saver.save(item, "bus");
  const second = saver.save(item, "camion");
  // Export starts while the slow first save is pending; a newer correction arrives mid-wait.
  const waiting = saver.idle();
  await sleep(50);
  const lastPromise = saver.save(item, "maquina");
  await waiting;
  const exported = await (await fetch(base + "/api/export")).json();  // export right after idle
  const last = await lastPromise;
  if (!(await second).ok) throw new Error("second save failed");
  console.log(JSON.stringify({ok: last.ok, shown: item.label, exported: exported.c1.label}));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_rapid_corrections_end_with_shown_label_exported_by_real_server(server, tmp_path):
    _, base, _ = server
    html = (STATIC / "index.html").read_text()
    js = html.split('<script id="saver">', 1)[1].split("</script>", 1)[0]
    saver_file = tmp_path / "saver_e2e.js"
    saver_file.write_text(js)
    code = E2E_JS % (json.dumps(str(saver_file)), json.dumps(base))
    proc = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == {"ok": True, "shown": "maquina", "exported": "maquina"}


SHORTCUT_JS = """
const { shortcutAllowed } = require(%s);
const ev = (tag, extra) => Object.assign({target: {tagName: tag}}, extra || {});
console.log(JSON.stringify({
  link: shortcutAllowed(ev("A")), button: shortcutAllowed(ev("BUTTON")),
  input: shortcutAllowed(ev("INPUT")), select: shortcutAllowed(ev("SELECT")),
  textarea: shortcutAllowed(ev("TEXTAREA")), editable: shortcutAllowed({target: {tagName: "DIV", isContentEditable: true}}),
  ctrl: shortcutAllowed(ev("DIV", {ctrlKey: true})), card: shortcutAllowed(ev("DIV")), body: shortcutAllowed(ev("BODY")),
}));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_enter_on_export_link_or_buttons_never_saves_a_label(server, tmp_path):
    # Shortcuts (Enter = accept pre-label, 1-4 = label) are ignored on interactive controls,
    # so pressing Enter on "Exportar JSON" downloads instead of saving.
    _, base, _ = server
    html = (STATIC / "index.html").read_text()
    js = html.split('<script id="saver">', 1)[1].split("</script>", 1)[0]
    f = tmp_path / "shortcut.js"
    f.write_text(js)
    proc = subprocess.run(["node", "-e", SHORTCUT_JS % json.dumps(str(f))], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == {"link": False, "button": False, "input": False, "select": False,
                                       "textarea": False, "editable": False, "ctrl": False,
                                       "card": True, "body": True}
    page = get(base + "/")[1].decode()
    assert "if (!shortcutAllowed(ev)) return;" in page


def test_browser_enter_on_export_downloads_without_saving(server):
    # Real keyboard activation in a browser (skipped when Playwright/Chromium is unavailable).
    pw = pytest.importorskip("playwright.sync_api")
    _, base, tmp = server
    with pw.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as exc:  # browser binaries not installed
            pytest.skip(f"chromium unavailable: {exc}")
        try:
            page = browser.new_page(accept_downloads=True)
            page.goto(base + "/")
            page.wait_for_selector("#export")
            page.wait_for_function("document.querySelectorAll('img').length > 0")
            page.focus("#export")
            with page.expect_download() as download:
                page.keyboard.press("Enter")
            assert json.loads(Path(download.value.path()).read_text()) == {}
            assert not (tmp / "labels.json").exists()  # Enter on the link saved nothing
            # Outside interactive controls, Enter still accepts the focused crop's pre-label.
            page.evaluate("document.activeElement && document.activeElement.blur()")
            page.keyboard.press("Enter")
            page.wait_for_function(
                "fetch('/api/export').then(r => r.json()).then(d => d.c1 && d.c1.label === 'bus')")
            assert json.loads((tmp / "labels.json").read_text())["c1"]["label"] == "bus"
        finally:
            browser.close()


def test_path_traversal_returns_404(server):
    _, base, _ = server
    assert get(base + "/crops/../index.csv")[0] == 404
    assert get(base + "/crops/..%2Findex.csv")[0] == 404
    assert get(base + "/crops/%2E%2E/index.csv")[0] == 404
    assert get(base + "/crops/missing.jpg")[0] == 404
