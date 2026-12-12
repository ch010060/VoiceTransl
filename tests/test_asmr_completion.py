from types import SimpleNamespace

import pytest

from scripts.asmr_gui.completion_summary import summarize
from scripts.asmr_gui.completion_dialog import CompletionDialog
from scripts.asmr_gui.controller import Controller
from scripts.asmr_gui.window import BatchWindow
from scripts.asmr_transcribe_lib.gui_plan import build_execution_plan


def batch(statuses, **overrides):
    tracks = [SimpleNamespace(track_id=str(i), work_id=str(i // 2)) for i in range(len(statuses))]
    plan = SimpleNamespace(planned_tracks=tracks, mode="full", settings={})
    result = dict(complete=True, outcome="completed",
                  tracks={str(i): {"status": status} for i, status in enumerate(statuses)})
    result.update(overrides)
    return plan, result


def test_mixed_library_counts_only_finished_tracks():
    plan, result = batch(["success"] * 508 + ["copied"] * 848 + ["skipped"] * 64 +
                         ["failed", "not_started"], outcome="completed_with_errors")
    for i, track in enumerate(plan.planned_tracks):
        track.work_id = str(i % 42 if i < 1420 else 42)
    result["tracks"]["1421"]["reason"] = "dependency_failed"
    summary = summarize(plan, result)
    assert (summary.tone, summary.works, summary.tracks) == ("error", "42 / 43", "1420 / 1422")
    assert "依賴未執行 1" in dict(summary.rows)["尚未完成"]


@pytest.mark.parametrize("status,outcome,complete,tone", [
    ("skipped", "completed", True, "success"), ("transcribed", "completed", True, "success"),
    ("cancelled", "cancelled", True, "stopped"), ("success", "interrupted", False, "error"),
    ("failed", "completed_with_errors", True, "error"),
])
def test_final_state(status, outcome, complete, tone):
    plan, result = batch([status], outcome=outcome, complete=complete)
    result["tracks"]["0"]["warnings"] = ["unverified_legacy"]
    summary = summarize(plan, result)
    assert summary.tone == tone
    if status == "skipped":
        assert "無需處理" in summary.detail


def test_cleanup_only_and_warning_deduplication():
    plan, result = batch(["success", "success"], intermediate_cleanup={"1": {"status": "partial_failed"}})
    assert summarize(plan, result).tone == "warning"
    result["tracks"]["1"]["warnings"] = ["SRT_TIMESTAMP_NORMALIZED", "SRT_TIMESTAMP_FALLBACK_USED"]
    summary = summarize(plan, result)
    assert summary.targets["warnings"] == ["1"]
    assert "容錯修復 1" in dict(summary.rows)["字幕警告"]
    assert "失敗 1" in dict(summary.rows)["中間檔清理"]


def test_review_filter_and_notification_lifecycle(qtbot, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from scripts.asmr_gui import window
    monkeypatch.setattr(window, "QSettings", lambda *_: QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat))
    root = tmp_path / "audio"
    for name in ("a", "b"):
        (root / name).mkdir(parents=True)
        (root / name / "01.wav").write_bytes(b"fixture")
    plan = build_execution_plan(root)
    c = Controller(state_root=tmp_path / "state")
    w = BatchWindow(c)
    qtbot.addWidget(w)
    w.show()
    model = c.run_model
    model.begin_run(plan, "run")
    selected = model.selected_work_ids.copy()
    w.tree.expand(w.proxy.index(0, 0))
    ids = [t.track_id for t in plan.planned_tracks]
    result = dict(run_id="run", plan_hash=plan.plan_hash, outcome="completed", complete=True,
                  tracks={key: dict(status="success", revision=1) for key in ids},
                  intermediate_cleanup={ids[1]: dict(status="partial_failed")})
    model.apply_reconciliation(result)
    assert w.findChild(CompletionDialog) is None
    w.notify_completion.setChecked(False)
    c.completed.emit(result)
    assert w.findChild(CompletionDialog) is None
    w.notify_completion.setChecked(True)
    w.showMinimized()
    qtbot.waitUntil(w.isMinimized)
    c.completed.emit(result)
    assert w.findChild(CompletionDialog) is None
    w.showNormal()
    qtbot.waitUntil(lambda: w.findChild(CompletionDialog) is not None)
    dlg = w.findChild(CompletionDialog)
    assert dlg.isVisible()
    dlg.accept()
    assert w.proxy.rowCount() == 1 and w.tree.isExpanded(w.proxy.index(0, 0))
    assert w.proxy.mapToSource(w.tree.currentIndex()) == w.tree_model.index_for_id(ids[1])
    assert "中間檔清理：失敗" in model.tracks[ids[1]].warnings
    w.filter_combo.setCurrentIndex(0)
    assert w.tree.isExpanded(w.proxy.index(0, 0))
    assert not w.tree.isExpanded(w.proxy.index(1, 0))
    assert model.selected_work_ids == selected
    w.close()
