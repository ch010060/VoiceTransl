"""Tests for PR-B: SRT quick preview, context menu/double-click, taskbar progress, jump-to-active, shortcuts."""
from __future__ import annotations

from uuid import uuid4

import pytest
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication

import scripts.asmr_gui.window as window_module
from scripts.asmr_gui.controller import Controller
from scripts.asmr_gui.srt_preview import SrtPreviewDialog, load_srt_preview_entries
from scripts.asmr_gui.taskbar_progress import TaskbarProgress
from scripts.asmr_gui.window import BatchWindow
from scripts.asmr_transcribe_lib.gui_plan import build_execution_plan


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def _isolated_prefs(monkeypatch, tmp_path):
    prefs = QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(window_module, "QSettings", lambda *args: prefs)
    return prefs


def test_srt_preview_dialog_search_fallback_and_external_open(app, tmp_path):
    srt = tmp_path / "01_story.zh-TW.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\n歡迎回來，席恩已經準備好紅茶了。\n\n"
        "2\n00:00:04,000 --> 00:00:06,500\n愛麗絲也在茶會等你哦。\n",
        encoding="utf-8",
    )
    opened = []
    dlg = SrtPreviewDialog(srt, open_external=lambda p: opened.append(p))
    try:
        assert dlg.count_label.text() == "2 句"
        assert "席恩" in dlg.viewer.toPlainText()
        assert "愛麗絲" in dlg.viewer.toPlainText()

        dlg.search_edit.setText("席恩")
        assert dlg.count_label.text() == "1 / 2 句"
        assert "席恩" in dlg.viewer.toPlainText()
        assert "愛麗絲" not in dlg.viewer.toPlainText()

        dlg.search_edit.setText("查無此詞")
        assert dlg.count_label.text() == "0 / 2 句"
        assert "找不到" in dlg.viewer.toPlainText()

        dlg.open_external_button.click()
        assert opened == [srt]
    finally:
        dlg.close()
        dlg.deleteLater()
        app.processEvents()

    # Non-standard raw text falls back gracefully instead of crashing
    raw_srt = tmp_path / "raw.srt"
    raw_srt.write_text("plain text fallback line", encoding="utf-8")
    entries, err = load_srt_preview_entries(raw_srt)
    assert err is None and len(entries) == 1 and "plain text fallback" in entries[0][2]


def test_context_menu_and_double_click_srt_preview_or_failure(app, tmp_path, monkeypatch):
    _isolated_prefs(monkeypatch, tmp_path)
    lib = tmp_path / "lib"
    audio = lib / "RJ001" / "01.wav"
    audio.parent.mkdir(parents=True, exist_ok=True)
    audio.write_bytes(b"RIFFwav")
    plan = build_execution_plan(lib, mode="full", skip_existing_subtitles=True)
    ctrl = Controller(state_root=tmp_path / "state", project_root=tmp_path)
    ctrl.set_root(str(lib))
    ctrl.run_model.load_plan(plan)
    win = BatchWindow(ctrl)
    opened = []
    previewed = []
    failures = []
    monkeypatch.setattr(win, "_open_local_path", lambda p: opened.append(p))
    monkeypatch.setattr(win, "_preview_subtitle", lambda p: previewed.append(p))
    monkeypatch.setattr(win, "_show_track_failure_summary", lambda t, s: failures.append((t.track_id, s.status)))
    try:
        track = plan.tracks[0]
        track_proxy = win.proxy.mapFromSource(win.tree_model.index_for_id(track.track_id, 0))

        # Before SRT exists: no preview/open-srt actions
        menu_before = win._build_tree_context_menu(track_proxy)
        actions_before = {a.text() for a in menu_before.actions() if not a.isSeparator()}
        assert "快速預覽字幕（.srt）" not in actions_before

        # Once final SRT exists: both preview and external open appear, and double-click previews
        srt_path = track.task.final_srt_path
        srt_path.write_text("1\n00:00:01,000 --> 00:00:02,000\n測試字幕\n", encoding="utf-8")
        menu_after = win._build_tree_context_menu(track_proxy)
        actions_after = {a.text(): a for a in menu_after.actions() if not a.isSeparator()}
        assert {"快速預覽字幕（.srt）", "開啟字幕檔（.srt）"} <= actions_after.keys()
        actions_after["快速預覽字幕（.srt）"].trigger()
        actions_after["開啟字幕檔（.srt）"].trigger()
        assert previewed == [srt_path]
        assert opened == [srt_path]

        win._on_tree_double_clicked(track_proxy)
        assert previewed == [srt_path, srt_path]

        # Failed track double-click prioritizes failure summary
        run_id = str(uuid4())
        ctrl.run_model.begin_run(plan, run_id)
        ctrl.run_model.apply_event({
            "event": "track_failed", "run_id": run_id, "work_id": track.work_id,
            "track_id": track.track_id, "track_revision": 1, "stage": "translation",
            "status": "failed", "elapsed_ms": 500, "payload": {"error": {"code": "TRANSLATION_FAILED"}},
        })
        track_proxy = win.proxy.mapFromSource(win.tree_model.index_for_id(track.track_id, 0))
        win._on_tree_double_clicked(track_proxy)
        assert failures == [(track.track_id, "failed")]
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()


def test_taskbar_progress_jump_to_active_and_shortcuts(app, tmp_path, monkeypatch):
    _isolated_prefs(monkeypatch, tmp_path)
    lib = tmp_path / "lib"
    for rel in ("RJ001/01.wav", "RJ002/01.wav"):
        p = lib / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"RIFFwav")
    plan = build_execution_plan(lib, mode="full")
    ctrl = Controller(state_root=tmp_path / "state", project_root=tmp_path)
    ctrl.set_root(str(lib))
    ctrl.run_model.load_plan(plan)
    win = BatchWindow(ctrl)
    win._taskbar = TaskbarProgress(enabled=False)
    scans = []
    monkeypatch.setattr(win, "_scan", lambda: scans.append(True))
    try:
        # Toolbar still has exact 7 primary buttons
        assert len(win.toolbar_buttons) == 7
        assert win.jump_active_button.isHidden()

        # Taskbar state mapping across controller lifecycle
        ctrl._set_state("SCANNING")
        win._sync()
        assert win._taskbar.last_state == "indeterminate"

        run_id = str(uuid4())
        ctrl.run_model.begin_run(plan, run_id)
        t0 = plan.planned_tracks[0]
        ctrl._set_state("RUNNING")
        ctrl.run_model.apply_event({
            "event": "asr_progress", "run_id": run_id, "work_id": t0.work_id,
            "track_id": t0.track_id, "track_revision": 1, "stage": "asr",
            "status": "running", "elapsed_ms": 500, "payload": {"reported_ratio": 0.5},
        })
        win._sync()
        assert win._taskbar.last_state == "normal"
        assert win._taskbar.last_progress[0] > 0
        assert not win.jump_active_button.isHidden()

        # Jump-to-active clears blocking search filter, expands parent Work, selects active Track
        win.search_edit.setText("NO_MATCH")
        assert win.proxy.rowCount() == 0
        win.jump_active_button.click()
        assert win.search_edit.text() == ""
        current = win.tree.currentIndex()
        assert current.isValid() and current.data(window_module.ROLE_NODE)["id"] == t0.track_id
        assert win.tree.isExpanded(current.parent())

        # Stopping state maps taskbar to paused; failed maps to error; finished clears
        ctrl._set_state("STOPPING")
        win._sync()
        assert win._taskbar.last_state == "paused"

        ctrl._set_state("RUNNING")
        ctrl.run_model.apply_event({
            "event": "track_failed", "run_id": run_id, "work_id": t0.work_id,
            "track_id": t0.track_id, "track_revision": 2, "stage": "asr",
            "status": "failed", "elapsed_ms": 900, "payload": {"error": {"code": "ASR_FAILED"}},
        })
        win._sync()
        assert win._taskbar.last_state == "error"

        ctrl._set_state("FINISHED")
        win._sync()
        assert win._taskbar.last_state == "none"

        # Shortcuts: Esc clears search; F5 triggers scan only when safe_to_edit
        win.search_edit.setText("RJ001")
        win._clear_search_shortcut()
        assert win.search_edit.text() == ""
        win._scan_shortcut()
        assert len(scans) == 1
        ctrl._set_state("RUNNING")
        win._scan_shortcut()
        assert len(scans) == 1
        ctrl._set_state("IDLE")
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()
