"""Unit and widget tests for streamlined toolbar, Work select/expand controls, and live stage counts."""
from __future__ import annotations

from uuid import uuid4

import pytest
from PyQt6.QtWidgets import QApplication

from scripts.asmr_gui.controller import Controller
from scripts.asmr_gui.window import BatchWindow
from scripts.asmr_transcribe_lib.gui_plan import build_execution_plan


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def test_streamlined_toolbar_select_all_expand_collapse_and_live_stage_counts(app, tmp_path):
    lib = tmp_path / "lib"
    for rel in ("RJ001/01.wav", "RJ001/02.wav", "RJ002/01.wav"):
        p = lib / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"wav")
    plan = build_execution_plan(lib, mode="full")
    ctrl = Controller(state_root=tmp_path / "state", project_root=tmp_path)
    ctrl.set_root(str(lib))
    ctrl.run_model.load_plan(plan)
    window = BatchWindow(ctrl)
    try:
        # 1. Streamlined 7-button toolbar (no duplicate journal button or redundant preferences dialog)
        assert len(window.toolbar_buttons) == 7
        assert not hasattr(window, "preferences_button")
        assert window.journal_button not in window.toolbar_buttons
        assert window.journal_button.isEnabled()

        # 2. Select all / Deselect all controls update RunModel atomically and honor safe_to_edit lock
        assert len(ctrl.run_model.selected_work_ids) == 2
        assert not window.select_all_button.isEnabled()
        assert window.deselect_all_button.isEnabled()

        window.deselect_all_button.click()
        assert len(ctrl.run_model.selected_work_ids) == 0
        assert window.select_all_button.isEnabled()
        assert not window.deselect_all_button.isEnabled()
        assert not window.start_button.isEnabled()

        window.select_all_button.click()
        assert len(ctrl.run_model.selected_work_ids) == 2
        assert window.start_button.isEnabled()

        # 3. Expand / Collapse controls toggle all visible works and remember state
        window.expand_all_button.click()
        assert all(window.tree.isExpanded(window.proxy.index(r, 0)) for r in range(window.proxy.rowCount()))
        assert len(window._expanded_work_ids) == 2

        window.collapse_all_button.click()
        assert all(not window.tree.isExpanded(window.proxy.index(r, 0)) for r in range(window.proxy.rowCount()))
        assert len(window._expanded_work_ids) == 0

        # 3b. Presentation filter & search changes must refresh expansion button enabled state
        window.filter_combo.setCurrentIndex(window.filter_combo.findData("selected"))
        window.deselect_all_button.click()
        assert window.proxy.rowCount() == 0
        assert not window.expand_all_button.isEnabled()
        assert not window.collapse_all_button.isEnabled()
        window.filter_combo.setCurrentIndex(window.filter_combo.findData("all"))
        assert window.proxy.rowCount() == 2
        assert window.expand_all_button.isEnabled()
        assert window.collapse_all_button.isEnabled()

        window.search_edit.setText("nonexistent-work-query")
        assert window.proxy.rowCount() == 0
        assert not window.expand_all_button.isEnabled()
        window.search_edit.setText("")
        assert window.proxy.rowCount() == 2
        assert window.expand_all_button.isEnabled()
        window.select_all_button.click()

        # 4. Live active-stage breakdown in footer and lock enforcement during run
        assert "設定：最多" in window.execution_label.text()
        run_id = str(uuid4())
        ctrl.run_model.begin_run(plan, run_id)
        t1, t2, t3 = plan.planned_tracks[0], plan.planned_tracks[1], plan.planned_tracks[2]
        for track, stage in ((t1, "asr"), (t2, "translation"), (t3, "waiting_asr")):
            ctrl.run_model.apply_event({
                "event": "stage_changed", "run_id": run_id, "work_id": track.work_id,
                "track_id": track.track_id, "track_revision": 1, "stage": stage,
                "status": "running", "elapsed_ms": 500, "payload": {"progress_mode": "indeterminate"},
            })
        window._sync()
        assert "執行中：ASR 1 · 翻譯 1 · 等待 1" in window.execution_label.text()
        assert not ctrl.run_model.set_all_works_selected(False)
        assert len(ctrl.run_model.selected_work_ids) == 2
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()
