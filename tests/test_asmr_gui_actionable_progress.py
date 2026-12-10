"""Tests for actionable batch progress/ETA, pending status & filter, and quick selection."""
from __future__ import annotations

from uuid import uuid4

import pytest
from PyQt6.QtWidgets import QApplication

from scripts.asmr_gui.controller import Controller
from scripts.asmr_gui.window import BatchWindow
from scripts.asmr_transcribe_lib.gui_plan import build_execution_plan

SRT = "1\n00:00:00,000 --> 00:00:01,000\nExisting subtitle\n\n"


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def _make_mixed_library(tmp_path):
    lib = tmp_path / "lib"
    # WorkDone: 2 tracks, both already have .srt (all-skip)
    for name in ("01.wav", "02.wav"):
        audio = lib / "WorkDone" / name
        audio.parent.mkdir(parents=True, exist_ok=True)
        audio.write_bytes(b"RIFFdone" + name.encode("utf-8"))
        audio.with_suffix(".srt").write_text(SRT, encoding="utf-8")
    # WorkMixed: 1 existing .srt + 2 process tracks
    for idx, name in enumerate(("01.wav", "02.wav", "03.wav"), start=1):
        audio = lib / "WorkMixed" / name
        audio.parent.mkdir(parents=True, exist_ok=True)
        audio.write_bytes(b"RIFFmixed" + bytes([idx]) * 16 + name.encode("utf-8"))
        if idx == 1:
            audio.with_suffix(".srt").write_text(SRT, encoding="utf-8")
    # WorkFresh: 1 process track
    audio = lib / "WorkFresh" / "01.wav"
    audio.parent.mkdir(parents=True, exist_ok=True)
    audio.write_bytes(b"RIFFfresh01")
    return lib


def test_scan_ready_labels_pending_filter_and_quick_select_pending(app, tmp_path):
    lib = _make_mixed_library(tmp_path)
    plan = build_execution_plan(lib, mode="full", skip_existing_subtitles=True)
    ctrl = Controller(state_root=tmp_path / "state", project_root=tmp_path)
    ctrl.set_root(str(lib))
    ctrl.run_model.load_plan(plan)
    window = BatchWindow(ctrl)
    try:
        by_name = {w.relative_path: w for w in plan.works}
        done_id = by_name["WorkDone"].work_id
        mixed_id = by_name["WorkMixed"].work_id
        fresh_id = by_name["WorkFresh"].work_id

        # 1. Scan-ready status labels distinguish all-skip, mixed, and fresh works/tracks
        assert window.tree_model.index_for_id(done_id, 1).data() == "已有字幕（全略過）"
        assert window.tree_model.index_for_id(mixed_id, 1).data() == "待執行 · 2 軌"
        assert window.tree_model.index_for_id(fresh_id, 1).data() == "待執行"

        done_track = plan.track_index[by_name["WorkDone"].track_ids[0]]
        fresh_track = plan.track_index[by_name["WorkFresh"].track_ids[0]]
        assert window.tree_model.index_for_id(done_track.track_id, 1).data() == "已有字幕（將略過） ⚠"
        assert window.tree_model.index_for_id(fresh_track.track_id, 1).data() == "待執行"

        # 2. Pre-run summary shows actionable vs skipped counts
        assert "待處理 3 軌" in window.summary_label.text()
        assert "將略過 3 軌" in window.summary_label.text()

        # 3. "pending" filter hides WorkDone and shows WorkMixed + WorkFresh
        window.filter_combo.setCurrentIndex(window.filter_combo.findData("pending"))
        assert window.proxy.rowCount() == 2
        visible_titles = {window.proxy.index(r, 0).data() for r in range(window.proxy.rowCount())}
        assert visible_titles == {"WorkMixed", "WorkFresh"}

        # 4. Quick-select pending selects only WorkMixed + WorkFresh
        assert window.select_pending_button.isEnabled()
        window.select_pending_button.click()
        assert ctrl.run_model.selected_work_ids == {mixed_id, fresh_id}
        assert not window.select_pending_button.isEnabled()
        assert window.select_all_button.isEnabled()
        assert "待處理 3 軌" in window.summary_label.text()
        assert "將略過 1 軌" in window.summary_label.text()
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_actionable_progress_bar_ignores_skips_computes_eta_and_failed_retry_select(app, tmp_path):
    lib = _make_mixed_library(tmp_path)
    plan = build_execution_plan(lib, mode="full", skip_existing_subtitles=True)
    ctrl = Controller(state_root=tmp_path / "state", project_root=tmp_path)
    ctrl.set_root(str(lib))
    window = BatchWindow(ctrl)
    try:
        run_id = str(uuid4())
        ctrl.run_model.begin_run(plan, run_id)
        ctrl.run_model.apply_event({
            "event": "run_started", "run_id": run_id, "work_id": None, "track_id": None,
            "track_revision": None, "stage": None, "status": "running", "elapsed_ms": 0, "payload": {},
        })

        skip_tracks = [t for t in plan.planned_tracks if t.task.action == "skip"]
        proc_tracks = [t for t in plan.planned_tracks if t.task.action != "skip"]
        assert len(skip_tracks) == 3 and len(proc_tracks) == 3

        # Resolving all 3 skipped tracks must NOT inflate actionable progress above 0%
        for i, t in enumerate(skip_tracks, start=1):
            ctrl.run_model.apply_event({
                "event": "track_finished", "run_id": run_id, "work_id": t.work_id, "track_id": t.track_id,
                "track_revision": 1, "stage": None, "status": "skipped", "elapsed_ms": 100 * i,
                "payload": {"outcome": "skipped"},
            })
        window._sync()
        assert window.batch_progress.maximum() == 3
        assert window.batch_progress.value() == 0
        assert "0 / 3 軌 · 0%" in window.batch_progress.format()
        assert "略過 3" in window.batch_progress.format()
        assert ctrl.run_model.batch_eta() is None

        # Start proc_tracks[0] and proc_tracks[1]; finish proc_tracks[0] after 10s -> ETA ~20s for 2 remaining
        ctrl.run_model.apply_event({
            "event": "track_started", "run_id": run_id, "work_id": proc_tracks[0].work_id, "track_id": proc_tracks[0].track_id,
            "track_revision": 1, "stage": "asr", "status": "running", "elapsed_ms": 1_000, "payload": {},
        })
        ctrl.run_model.apply_event({
            "event": "track_started", "run_id": run_id, "work_id": proc_tracks[1].work_id, "track_id": proc_tracks[1].track_id,
            "track_revision": 1, "stage": "asr", "status": "running", "elapsed_ms": 1_500, "payload": {},
        })
        ctrl.run_model.apply_event({
            "event": "track_finished", "run_id": run_id, "work_id": proc_tracks[0].work_id, "track_id": proc_tracks[0].track_id,
            "track_revision": 2, "stage": None, "status": "success", "elapsed_ms": 11_000,
            "payload": {"outcome": "success"},
        })
        window._sync()
        eta = ctrl.run_model.batch_eta()
        assert eta is not None and 15.0 <= eta <= 30.0
        assert window.batch_progress.value() == 1
        assert "1 / 3 軌 · 33%" in window.batch_progress.format()
        assert "剩餘約" in window.batch_progress.format()

        # Fail proc_tracks[1] and finish run -> ETA clears, select_failed_button appears
        ctrl.run_model.apply_event({
            "event": "track_failed", "run_id": run_id, "work_id": proc_tracks[1].work_id, "track_id": proc_tracks[1].track_id,
            "track_revision": 2, "stage": "translation", "status": "failed", "elapsed_ms": 15_000,
            "payload": {"error": {"code": "TRANSLATION_FAILED"}},
        })
        ctrl.run_model.apply_event({
            "event": "run_finished", "run_id": run_id, "work_id": None, "track_id": None,
            "track_revision": None, "stage": None, "status": "completed_with_errors", "elapsed_ms": 15_500, "payload": {},
        })
        ctrl.run_model.locked = False
        window._sync()
        assert ctrl.run_model.batch_eta() is None
        assert "剩餘約" not in window.batch_progress.format()
        assert not window.select_failed_button.isHidden()

        # Even after deselecting all, "僅選失敗" selects only the failed work
        window.deselect_all_button.click()
        assert not ctrl.run_model.selected_work_ids
        assert not window.select_failed_button.isHidden()
        assert window.select_failed_button.isEnabled()
        window.select_failed_button.click()
        assert ctrl.run_model.selected_work_ids == {proc_tracks[1].work_id}
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_all_skipped_catalog_progress_caption(app, tmp_path):
    lib = tmp_path / "all_skip"
    audio = lib / "WorkOnlyDone" / "01.wav"
    audio.parent.mkdir(parents=True)
    audio.write_bytes(b"RIFFdone")
    audio.with_suffix(".srt").write_text(SRT, encoding="utf-8")

    plan = build_execution_plan(lib, mode="full", skip_existing_subtitles=True)
    ctrl = Controller(state_root=tmp_path / "state", project_root=tmp_path)
    ctrl.set_root(str(lib))
    ctrl.run_model.load_plan(plan)
    window = BatchWindow(ctrl)
    try:
        assert "全部 1 軌已有字幕" in window.batch_progress.format()
        assert not window.select_pending_button.isEnabled()
        run_id = str(uuid4())
        ctrl.run_model.begin_run(plan, run_id)
        t = plan.planned_tracks[0]
        ctrl.run_model.apply_event({
            "event": "track_finished", "run_id": run_id, "work_id": t.work_id, "track_id": t.track_id,
            "track_revision": 1, "stage": None, "status": "skipped", "elapsed_ms": 50,
            "payload": {"outcome": "skipped"},
        })
        window._sync()
        assert "全部 1 軌已略過 · 100%" in window.batch_progress.format()
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()
