"""Widget and model tests for PR-A GUI visual polish, readability, log filtering, and empty state."""
from __future__ import annotations

from uuid import uuid4

import pytest
from PyQt6.QtCore import QRect, QSettings, Qt
from PyQt6.QtGui import QPainter, QPixmap
from PyQt6.QtWidgets import QApplication, QPushButton, QStyleOptionViewItem

import scripts.asmr_gui.window as window_module
from scripts.asmr_gui.completion_dialog import CompletionDialog
from scripts.asmr_gui.completion_summary import Completion
from scripts.asmr_gui.controller import Controller
from scripts.asmr_gui.delegates import ProgressDelegate, StatusBadgeDelegate
from scripts.asmr_gui.settings import SettingsDialog, default_settings
from scripts.asmr_gui.window import BatchWindow, _classify_log_level
from scripts.asmr_transcribe_lib.gui_plan import build_execution_plan


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def _isolated_prefs(monkeypatch, tmp_path):
    prefs = QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(window_module, "QSettings", lambda *args: prefs)
    return prefs


def _make_library(tmp_path):
    lib = tmp_path / "lib"
    for rel in ("RJ001/01.wav", "RJ001/02.wav", "RJ002/01.wav"):
        p = lib / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"RIFFwav")
    return lib


def test_status_badge_work_hierarchy_and_busy_stripe_timer(app, tmp_path, monkeypatch):
    _isolated_prefs(monkeypatch, tmp_path)
    lib = _make_library(tmp_path)
    plan = build_execution_plan(lib, mode="full")
    ctrl = Controller(state_root=tmp_path / "state", project_root=tmp_path)
    ctrl.set_root(str(lib))
    ctrl.run_model.load_plan(plan)
    win = BatchWindow(ctrl)
    try:
        # Column 1 has StatusBadgeDelegate; Column 2 has ProgressDelegate
        assert isinstance(win.tree.itemDelegateForColumn(1), StatusBadgeDelegate)
        assert isinstance(win.tree.itemDelegateForColumn(2), ProgressDelegate)

        # Work row has tinted BackgroundRole and column 3 uses monospace font
        work_idx0 = win.tree_model.index(0, 0)
        work_idx3 = win.tree_model.index(0, 3)
        assert win.tree_model.data(work_idx0, Qt.ItemDataRole.BackgroundRole) is not None
        col3_font = win.tree_model.data(work_idx3, Qt.ItemDataRole.FontRole)
        assert col3_font is not None and col3_font.family()

        # Paint both delegates onto an offscreen pixmap to verify no painter crashes
        pix = QPixmap(320, 36)
        painter = QPainter(pix)
        try:
            opt = QStyleOptionViewItem()
            opt.rect = QRect(0, 0, 220, 32)
            opt.widget = win.tree
            win._status_delegate.paint(painter, opt, win.proxy.index(0, 1))
            win._progress_delegate.paint(painter, opt, win.proxy.index(0, 2))
        finally:
            painter.end()

        # Busy stripe timer stays stopped when idle, starts on active indeterminate ASR, stops once ratio reported
        assert not win._busy_timer.isActive()
        run_id = str(uuid4())
        ctrl.run_model.begin_run(plan, run_id)
        track = plan.planned_tracks[0]
        ctrl.run_model.apply_event({
            "event": "stage_changed", "run_id": run_id, "work_id": track.work_id,
            "track_id": track.track_id, "track_revision": 1, "stage": "asr",
            "status": "running", "elapsed_ms": 200, "payload": {"progress_mode": "indeterminate"},
        })
        win._sync()
        assert win._busy_timer.isActive()
        before_offset = win._progress_delegate.stripe_offset
        win._tick_busy_stripes()
        assert win._progress_delegate.stripe_offset != before_offset

        ctrl.run_model.apply_event({
            "event": "asr_progress", "run_id": run_id, "work_id": track.work_id,
            "track_id": track.track_id, "track_revision": 2, "stage": "asr",
            "status": "running", "elapsed_ms": 600, "payload": {"reported_ratio": 0.5},
        })
        win._sync()
        assert not win._busy_timer.isActive()
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()


def test_semantic_summary_health_dots_and_clickable_recheck(app, tmp_path, monkeypatch):
    _isolated_prefs(monkeypatch, tmp_path)
    lib = _make_library(tmp_path)
    plan = build_execution_plan(lib, mode="full")
    ctrl = Controller(state_root=tmp_path / "state", project_root=tmp_path)
    ctrl.set_root(str(lib))
    ctrl.run_model.load_plan(plan)
    win = BatchWindow(ctrl)
    checks = []
    monkeypatch.setattr(ctrl, "check_backends", lambda: checks.append(True))
    try:
        # Pre-run semantic segments preserve plain text compatibility
        assert "待處理 3 軌" in win.summary_label.text()
        assert len(win.summary_label._segments) >= 4

        # Failed count turns emphasized error pill on
        run_id = str(uuid4())
        ctrl.run_model.begin_run(plan, run_id)
        t0 = plan.planned_tracks[0]
        ctrl.run_model.apply_event({
            "event": "track_failed", "run_id": run_id, "work_id": t0.work_id,
            "track_id": t0.track_id, "track_revision": 1, "stage": "asr",
            "status": "failed", "elapsed_ms": 500, "payload": {"error": {"code": "ASR_FAILED"}},
        })
        win._sync()
        failed_segs = [seg for seg in win.summary_label._segments if "失敗 1" in seg[0]]
        assert failed_segs and failed_segs[0][1] == "error" and failed_segs[0][2] is True

        # Health dot colors reflect available / error / unchecked / not-needed
        win._backend({
            "asr": {"backend": "native", "device": "cuda", "available": True},
            "translation": {"api_reachable": False, "error_code": "SAKURA_UNREACHABLE"},
        })
        assert "#5cdbab" in win.asr_dot.styleSheet()
        assert "#ff8795" in win.translation_dot.styleSheet()
        assert win.asr_label.text() == "ASR · NATIVE | 本機可用 · CUDA"

        # Clicking footer chip triggers check_backends when safe_to_edit
        win.asr_chip.clicked.emit()
        assert len(checks) == 1
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()


def test_log_classification_filter_counters_and_clear(app, tmp_path, monkeypatch):
    _isolated_prefs(monkeypatch, tmp_path)
    assert _classify_log_level("[19:00:01] [失敗摘要] 錯誤代碼：X") == "error"
    assert _classify_log_level("[19:00:02] 警告：觸發救援") == "warn"
    assert _classify_log_level("[19:00:03] 已完成 01.wav") == "success"
    assert _classify_log_level("[19:00:04] 掃描開始") == "info"
    # Zero-failure work & batch summaries must NOT be misclassified as errors
    assert _classify_log_level("[19:00:05] [RJ001] 作品結算 · 成功 2／僅轉錄 0／複製 0／略過 1／失敗 0／停止 0／未執行 0") == "success"
    assert _classify_log_level("[19:00:05] 批次結束：執行完成 · 成功 0／僅轉錄 0／複製 0／略過 3／失敗 0／停止 0／未執行 0") == "success"
    assert _classify_log_level("[19:00:05] [RJ001] 作品結算（未完整完成） · 成功 1／失敗 0／停止 1／未執行 0") == "warn"
    assert _classify_log_level("[19:00:05] [RJ001] 作品結算（含失敗） · 成功 1／失敗 1／停止 0／未執行 0") == "error"
    # Formatter-generated quality warnings on completed tracks must classify as warn (not success)
    assert _classify_log_level("[19:00:06] [RJ001] 01.wav 完成翻譯 · 轉錄內容高度重複，請核對原音 · 10s") == "warn"
    assert _classify_log_level("[19:00:06] [RJ001] 01.wav 完成翻譯 · 已局部重辨識修復或清理幻覺字幕 · 10s") == "warn"
    assert _classify_log_level("[19:00:06] [RJ001] 01.wav 完成翻譯 · SRT_TIMESTAMP_FALLBACK_USED（單段小幅倒退已受限修復） · 10s") == "warn"
    assert _classify_log_level("[19:00:06] [RJ001] 01.wav 完成翻譯 · SRT_TIMESTAMP_NORMALIZED（時間軸已受限正規化） · 10s") == "warn"
    assert _classify_log_level("[19:00:06] [批次] 使用者要求停止 · 計畫 2 音軌 · 成功 1／失敗 0／停止 1／未執行 0") == "warn"

    ctrl = Controller(state_root=tmp_path / "state", project_root=tmp_path)
    win = BatchWindow(ctrl)
    try:
        win._clear_log_display()
        win._append_log("[19:00:01] 掃描開始")
        win._append_log("[19:00:02] 已完成 01.wav")
        win._append_log("[19:00:03] 警告：局部重試")
        win._append_log("[19:00:04] [失敗摘要] 錯誤代碼：ASR_FAILED")

        assert win.log_error_badge.text() == "1 錯誤"
        assert not win.log_error_badge.isHidden()
        assert win.log_warn_badge.text() == "1 警告"
        assert not win.log_warn_badge.isHidden()
        assert "掃描開始" in win.log_view.toPlainText()

        # Filter to warnings/errors only
        win.log_issues_only.setChecked(True)
        filtered_text = win.log_view.toPlainText()
        assert "掃描開始" not in filtered_text
        assert "已完成" not in filtered_text
        assert "警告：局部重試" in filtered_text
        assert "ASR_FAILED" in filtered_text

        # Unfilter restores all lines
        win.log_issues_only.setChecked(False)
        assert "掃描開始" in win.log_view.toPlainText()
        assert "ASR_FAILED" in win.log_view.toPlainText()

        # Clear display empties view and hides badges
        win.log_clear_button.click()
        assert win.log_view.toPlainText() == ""
        assert win.log_error_badge.isHidden()
        assert win.log_warn_badge.isHidden()
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()


def test_empty_state_overlay_and_filter_reset(app, tmp_path, monkeypatch):
    _isolated_prefs(monkeypatch, tmp_path)
    lib = _make_library(tmp_path)
    plan = build_execution_plan(lib, mode="full")
    ctrl = Controller(state_root=tmp_path / "state", project_root=tmp_path)
    win = BatchWindow(ctrl)
    try:
        # Unscanned: empty overlay shown without reset button
        assert not win._empty_overlay.isHidden()
        assert "拖放" in win._empty_title.text()
        assert win.empty_reset_button.isHidden()

        # Loaded plan: overlay hidden
        ctrl.set_root(str(lib))
        ctrl.run_model.load_plan(plan)
        win._sync()
        assert win._empty_overlay.isHidden()

        # Non-matching query: overlay shown WITH reset button
        win.search_edit.setText("NO_MATCH_999")
        assert not win._empty_overlay.isHidden()
        assert not win.empty_reset_button.isHidden()

        # Clicking reset restores rows and hides overlay
        win.empty_reset_button.click()
        assert win.search_edit.text() == ""
        assert win.proxy.rowCount() == 2
        assert win._empty_overlay.isHidden()
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()


def test_titlebar_mac_dots_badge_settings_hiding_and_completion_dialog(app, tmp_path, monkeypatch):
    _isolated_prefs(monkeypatch, tmp_path)
    ctrl = Controller(state_root=tmp_path / "state", project_root=tmp_path)
    win = BatchWindow(ctrl)
    try:
        # macOS top-left dots preserved; v1.0 removed; live backend badge shown
        dots = win.title_bar.findChildren(QPushButton, "windowDot")
        assert len(dots) == 3
        assert "v1.0" not in win.windowTitle()
        assert "Native CT2" in win.title_bar.backend_badge.text()

        ctrl.apply_settings(default_settings(), mode="transcribe_only", limit=None)
        assert "僅轉錄" in win.title_bar.backend_badge.text()
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()

    # SettingsDialog hides irrelevant backend rows while preserving enabled state contract
    dlg = SettingsDialog(default_settings(), mode="full", limit=None)
    try:
        assert not dlg.fields["kotoba_device"].isEnabled()
        assert not dlg._asr_form.isRowVisible(dlg.fields["kotoba_device"])
        assert not dlg._asr_form.isRowVisible(dlg.fields["faster_whisper_param"])

        backend = dlg.fields["transcribe_backend"]
        backend.setCurrentIndex(backend.findData("xxl"))
        assert dlg._asr_form.isRowVisible(dlg.fields["faster_whisper_param"])
        assert not dlg._asr_form.isRowVisible(dlg.fields["kotoba_device"])

        backend.setCurrentIndex(backend.findData("kotoba"))
        assert dlg._asr_form.isRowVisible(dlg.fields["kotoba_device"])
        assert not dlg._asr_form.isRowVisible(dlg.fields["faster_whisper_param"])
    finally:
        dlg.close()
        dlg.deleteLater()
        app.processEvents()

    # CompletionDialog renders cleanly with unified THEME stylesheet
    summary = Completion(
        tone="success", title="全部完成", detail="共處理 2 部作品",
        works="2 / 2", tracks="3 / 3", rows=(),
        filters={"issues": set(), "warnings": set(), "unfinished": set()},
        targets={"issues": [], "warnings": [], "unfinished": []},
        notes={},
    )
    cdlg = CompletionDialog(summary, 42.0)
    try:
        assert "#111923" in cdlg.styleSheet()
    finally:
        cdlg.close()
        cdlg.deleteLater()
        app.processEvents()
