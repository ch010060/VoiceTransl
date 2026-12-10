"""Tests for tree context menu, window state persistence, drag-and-drop, and settings polish."""
from __future__ import annotations

import json
from uuid import uuid4

import pytest
from PyQt6.QtCore import QMimeData, QPointF, QSettings, Qt, QUrl
from PyQt6.QtGui import QDragEnterEvent, QDropEvent
from PyQt6.QtWidgets import QApplication

import scripts.asmr_gui.window as window_module
from scripts.asmr_gui.controller import Controller
from scripts.asmr_gui.settings import SettingsDialog, default_settings
from scripts.asmr_gui.window import BatchWindow
from scripts.asmr_transcribe_lib.gui_plan import build_execution_plan


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def _make_library(tmp_path):
    lib = tmp_path / "lib"
    audio = lib / "RJ001" / "01.wav"
    audio.parent.mkdir(parents=True, exist_ok=True)
    audio.write_bytes(b"RIFFtest01")
    return lib


def test_tree_context_menu_work_track_and_failed_diagnostics(app, tmp_path, monkeypatch):
    prefs = QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(window_module, "QSettings", lambda *args: prefs)

    lib = _make_library(tmp_path)
    plan = build_execution_plan(lib, mode="full", skip_existing_subtitles=True)
    ctrl = Controller(state_root=tmp_path / "state", project_root=tmp_path)
    ctrl.set_root(str(lib))
    window = BatchWindow(ctrl)
    opened = []
    copied = []
    monkeypatch.setattr(window, "_open_local_path", lambda p: opened.append(p))
    monkeypatch.setattr(window, "_copy_text", lambda s: copied.append(s))
    try:
        ctrl.run_model.load_plan(plan)
        work = plan.works[0]
        track = plan.tracks[0]

        # 1. Work row context menu
        work_proxy = window.proxy.mapFromSource(window.tree_model.index_for_id(work.work_id, 0))
        work_menu = window._build_tree_context_menu(work_proxy)
        assert work_menu is not None
        work_actions = {a.text(): a for a in work_menu.actions() if not a.isSeparator()}
        assert {"開啟作品資料夾", "複製作品名稱", "複製資料夾路徑"} <= work_actions.keys()
        work_actions["開啟作品資料夾"].trigger()
        work_actions["複製作品名稱"].trigger()
        assert opened[-1] == lib / "RJ001"
        assert copied[-1] == "RJ001"

        # 2. Failed track context menu with matching run error diagnostic
        run_id = str(uuid4())
        run_dir = tmp_path / "state" / "runs" / run_id
        error_file = run_dir / "logs" / f"{track.track_id}.error.json"
        error_file.parent.mkdir(parents=True, exist_ok=True)
        error_file.write_text(json.dumps({
            "code": "TRANSLATION_FAILED",
            "stage": "translation",
            "reason": "Sakura 翻譯請求失敗",
            "track_id": track.track_id,
            "work_id": track.work_id,
        }), encoding="utf-8")

        ctrl.last_run_dir = run_dir
        ctrl.run_model.begin_run(plan, run_id)
        ctrl.run_model.apply_event({
            "event": "track_failed", "run_id": run_id, "work_id": track.work_id, "track_id": track.track_id,
            "track_revision": 1, "stage": "translation", "status": "failed", "elapsed_ms": 1000,
            "payload": {"error": {"code": "TRANSLATION_FAILED"}},
        })
        track_proxy = window.proxy.mapFromSource(window.tree_model.index_for_id(track.track_id, 0))
        track_menu = window._build_tree_context_menu(track_proxy)
        assert track_menu is not None
        track_actions = {a.text(): a for a in track_menu.actions() if not a.isSeparator()}
        assert {"開啟所在資料夾", "複製音檔名稱", "複製音檔路徑", "檢視失敗摘要", "開啟錯誤診斷檔"} <= track_actions.keys()
        track_actions["開啟錯誤診斷檔"].trigger()
        assert opened[-1] == error_file
        summary = window._format_track_failure_summary(track, ctrl.run_model.tracks[track.track_id])
        assert "TRANSLATION_FAILED" in summary and "Sakura 翻譯請求失敗" in summary

        # Stale run_dir from a different run_id must not expose error file
        ctrl.last_run_dir = tmp_path / "state" / "runs" / str(uuid4())
        assert window._track_error_path(track.track_id) is None
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_window_state_persistence_and_drag_drop_directory(app, tmp_path, monkeypatch):
    prefs_path = str(tmp_path / "prefs.ini")
    monkeypatch.setattr(window_module, "QSettings", lambda *args: QSettings(prefs_path, QSettings.Format.IniFormat))

    lib = _make_library(tmp_path)
    ctrl1 = Controller(state_root=tmp_path / "state", project_root=tmp_path)
    win1 = BatchWindow(ctrl1)
    try:
        win1.resize(1360, 900)
        win1.tree.header().resizeSection(1, 240)
        win1.tree.header().resizeSection(2, 270)
        win1.tree.header().resizeSection(3, 135)
        win1.splitter.setSizes([520, 210])
        app.processEvents()
        expected_splitter = win1.splitter.sizes()
        # Collapse logs before closing to verify restored split survives collapsed startup.
        win1.log_toggle.setChecked(False)
        win1._toggle_logs()
        app.processEvents()
    finally:
        win1.close()
        win1.deleteLater()
        app.processEvents()

    # Reopen (logs start collapsed) and verify column widths + saved splitter sizes survive
    ctrl2 = Controller(state_root=tmp_path / "state", project_root=tmp_path)
    win2 = BatchWindow(ctrl2)
    scanned = []
    monkeypatch.setattr(win2, "_set_root_and_scan", lambda p: scanned.append(p) or True)
    try:
        assert not win2.log_toggle.isChecked()
        assert win2.tree.header().sectionSize(1) == 240
        assert win2.tree.header().sectionSize(2) == 270
        assert win2.tree.header().sectionSize(3) == 135
        assert getattr(win2, "_expanded_log_sizes", None) == expected_splitter

        # Drag-and-drop a regular file must be ignored
        file_mime = QMimeData()
        file_mime.setUrls([QUrl.fromLocalFile(str(lib / "RJ001" / "01.wav"))])
        file_drag = QDragEnterEvent(QPointF(10, 10).toPoint(), Qt.DropAction.CopyAction, file_mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        win2.dragEnterEvent(file_drag)
        assert not file_drag.isAccepted()

        # Drag-and-drop a directory must be accepted and trigger scan
        dir_mime = QMimeData()
        dir_mime.setUrls([QUrl.fromLocalFile(str(lib))])
        dir_drag = QDragEnterEvent(QPointF(10, 10).toPoint(), Qt.DropAction.CopyAction, dir_mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        win2.dragEnterEvent(dir_drag)
        assert dir_drag.isAccepted()

        dir_drop = QDropEvent(QPointF(10, 10), Qt.DropAction.CopyAction, dir_mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        win2.dropEvent(dir_drop)
        assert dir_drop.isAccepted()
        assert scanned == [str(lib)]

        # Busy state must refuse drops
        ctrl2._set_state("RUNNING")
        busy_drag = QDragEnterEvent(QPointF(10, 10).toPoint(), Qt.DropAction.CopyAction, dir_mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        win2.dragEnterEvent(busy_drag)
        assert not busy_drag.isAccepted()
        ctrl2._set_state("IDLE")
    finally:
        win2.close()
        win2.deleteLater()
        app.processEvents()


def test_settings_dialog_toggles_backend_specific_fields(app):
    dialog = SettingsDialog(default_settings())
    try:
        # Default backend is native -> kotoba & xxl-only fields disabled
        assert dialog.fields["transcribe_backend"].currentData() == "native"
        assert not dialog.fields["kotoba_device"].isEnabled()
        assert not dialog.fields["kotoba_chunk_length"].isEnabled()
        assert not dialog.fields["faster_whisper_param"].isEnabled()

        # Switch to xxl -> command template enabled, kotoba still disabled
        backend = dialog.fields["transcribe_backend"]
        backend.setCurrentIndex(backend.findData("xxl"))
        assert dialog.fields["faster_whisper_param"].isEnabled()
        assert not dialog.fields["kotoba_device"].isEnabled()
        assert not dialog.fields["kotoba_chunk_length"].isEnabled()

        # Switch to kotoba -> kotoba fields enabled, xxl command template disabled
        backend.setCurrentIndex(backend.findData("kotoba"))
        assert dialog.fields["kotoba_device"].isEnabled()
        assert dialog.fields["kotoba_chunk_length"].isEnabled()
        assert not dialog.fields["faster_whisper_param"].isEnabled()

        # Values still round-trip cleanly regardless of disabled state
        values, mode, limit = dialog.values()
        assert values["transcribe_backend"] == "kotoba"
        assert mode == "full" and limit is None
    finally:
        dialog.close()
        dialog.deleteLater()
        app.processEvents()
