from pathlib import Path

WF = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def test_pages_deploys_docs_after_successful_scan():  # S4
    t = (WF / "pages.yml").read_text()
    for s in ("actions/configure-pages@", "actions/upload-pages-artifact@",
              "actions/deploy-pages@", "path: docs", 'workflows: ["Scan imagery"]',
              "conclusion == 'success'", "pages: write", "id-token: write", "contents: read"):
        assert s in t


def test_scan_commit_survives_missing_outputs_and_moved_main():  # S2
    t = (WF / "scan.yml").read_text()
    assert "mkdir -p docs/data docs/thumbs" in t
    assert "git add -A -- data docs/data docs/thumbs" in t
    assert "git pull --rebase origin main" in t
    assert "if: ${{ !cancelled() }}" in t


def test_scan_steps_are_time_bounded_and_need_progress():  # S2
    t = (WF / "scan.yml").read_text()
    assert "timeout --kill-after=2m 40m" in t and "timeout --kill-after=2m 245m" in t
    assert t.count("timed out without saving") == 2
    assert "continue-on-error" not in t
    assert "-eq 137" not in t.replace("# 137", "")


def test_scan_classifies_new_oam_candidates_before_commit():  # T6
    t = (WF / "scan.yml").read_text()
    assert "uv run maquinaria-amarilla classify" in t
    assert t.index("maquinaria-amarilla oam") < t.index("maquinaria-amarilla classify") < t.index("Commit data")


def test_classify_step_is_bounded_and_survives_a_failed_oam_step():  # R3-001
    t = (WF / "scan.yml").read_text()
    step = t[t.index("- name: Classify OAM candidates"):t.index("- name: Sentinel-2")]
    assert "timeout-minutes: 15" in step
    assert "if: ${{ !cancelled() && steps.tests.outcome == 'success' }}" in step
