"""Unit tests for scan controller load dedupe, historical pre-filtering, and exact matcher pruning."""
from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest
from PyQt6.QtWidgets import QApplication

from scripts.asmr_gui import controller as controller_module
from scripts.asmr_gui.controller import Controller
from scripts.asmr_transcribe_lib import gui_plan, gui_plan_io, planner
from scripts.asmr_transcribe_lib.gui_plan_io import save_plan


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def test_fast_group_same_content_tasks_is_exact_match_with_baseline(tmp_path, monkeypatch):
    work = tmp_path / "RJ001"
    names = [
        "wav/01_甘いささやき耳かきボイス.wav",
        "mp3/01_甘いささやき耳かきボイス.mp3",
        "se/【SEなし】01_甘いささやき耳かきボイス.mp3",
        "cut/01_甘いささやき耳かきボイス(SECut).flac",
        "alt/01_甘いささやき耳かきボイ.mp3",  # fuzzy >= 0.88
        "wav/02_甘いささやき耳かきボイス.wav",  # different number guard
        "mp3/02_甘いささやき耳かきボイス.mp3",
        "wav/03_short.wav",
        "mp3/03_shorx.mp3",  # < 8 chars
        "wav/04_completely_different_title_abcdef.wav",
        "mp3/04_another_unrelated_track_xyz123.mp3",
    ]
    for rel in names:
        p = work / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"audio")

    tasks = planner.discover_audio_tasks(tmp_path)
    fast_groups = [[t.audio_path for t in g] for g in planner._group_same_content_tasks(tasks)]

    # Force unpruned fallback path by wrapping _same_content_task
    orig = planner._same_content_task
    monkeypatch.setattr(planner, "_same_content_task", lambda *a: orig(*a))
    baseline_groups = [[t.audio_path for t in g] for g in planner._group_same_content_tasks(tasks)]

    assert fast_groups == baseline_groups


def test_controller_scan_reuses_validated_plan_without_duplicate_load_plan(app, tmp_path, monkeypatch):
    lib = tmp_path / "lib"
    audio = lib / "RJ001" / "track01.wav"
    audio.parent.mkdir(parents=True)
    audio.write_bytes(b"wav")
    plan = gui_plan.build_execution_plan(lib, skip_existing_subtitles=True)
    run_dir = tmp_path / "state" / "runs" / str(uuid4())
    run_dir.mkdir(parents=True)
    digest = save_plan(plan, run_dir / "plan.json")
    (run_dir / "scan.json").write_text(json.dumps({
        "schema_version": "1.0",
        "run_id": run_dir.name,
        "operation": "scan",
        "plan_hash": plan.plan_hash,
        "transport_hash": digest,
        "executable": True,
        "work_ids": [w.work_id for w in plan.works],
        "track_ids": [t.track_id for t in plan.planned_tracks],
        "issue_codes": [],
    }), encoding="utf-8")

    class FakeManaged:
        def __init__(self, *, validated_plan, validated_transport_hash):
            self.run_dir = run_dir
            self.validated_plan = validated_plan
            self.validated_transport_hash = validated_transport_hash
            self.process = None

        def start(self):
            pass

        def wait(self, timeout=None):
            return {"cleanup_verified": True, "result": {"complete": True}}

    load_calls = []
    real_load = controller_module.load_plan

    def spy_load(*args, **kwargs):
        load_calls.append(args)
        return real_load(*args, **kwargs)

    monkeypatch.setattr(controller_module, "load_plan", spy_load)

    # 1. With matching validated_plan + transport_hash -> zero redundant load_plan calls
    ctrl = Controller(
        state_root=tmp_path / "state",
        operation_factory=lambda *a, **kw: FakeManaged(validated_plan=plan, validated_transport_hash=digest),
    )
    try:
        ctrl.set_root(str(lib))
        intent = ctrl._new_intent("scan")
        ctrl._scan(intent)
        assert len(load_calls) == 0
    finally:
        ctrl.request_close()

    # 2. Without validated_plan -> cleanly falls back to load_plan
    ctrl2 = Controller(
        state_root=tmp_path / "state",
        operation_factory=lambda *a, **kw: FakeManaged(validated_plan=None, validated_transport_hash=None),
    )
    try:
        ctrl2.set_root(str(lib))
        intent2 = ctrl2._new_intent("scan")
        ctrl2._scan(intent2)
        assert len(load_calls) == 1
    finally:
        ctrl2.request_close()


def test_historical_display_prefilters_incomplete_and_other_root_before_decode(app, tmp_path, monkeypatch):
    lib_a = tmp_path / "lib_a"
    lib_b = tmp_path / "lib_b"
    for lib in (lib_a, lib_b):
        p = lib / "RJ001" / "01.wav"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"wav")

    plan_a = gui_plan.build_execution_plan(lib_a, skip_existing_subtitles=True)
    plan_b = gui_plan.build_execution_plan(lib_b, skip_existing_subtitles=True)
    state_root = tmp_path / "state"
    runs_root = state_root / "runs"

    # Candidate 1: incomplete run for lib_a -> must skip before decode_plan
    inc_dir = runs_root / str(uuid4())
    inc_dir.mkdir(parents=True)
    save_plan(plan_a, inc_dir / "plan.json")
    (inc_dir / "result.json").write_text(json.dumps({"run_id": inc_dir.name, "complete": False, "outcome": "interrupted"}), encoding="utf-8")

    # Candidate 2: completed run for lib_b -> must skip via root peek before decode_plan
    other_dir = runs_root / str(uuid4())
    other_dir.mkdir(parents=True)
    save_plan(plan_b, other_dir / "plan.json")
    (other_dir / "result.json").write_text(json.dumps({"run_id": other_dir.name, "complete": True, "outcome": "completed"}), encoding="utf-8")

    decode_calls = []
    real_decode = controller_module.decode_plan

    def spy_decode(*args, **kwargs):
        decode_calls.append(1)
        return real_decode(*args, **kwargs)

    monkeypatch.setattr(controller_module, "decode_plan", spy_decode)
    ctrl = Controller(state_root=state_root)
    try:
        ctrl.set_root(str(lib_a))
        intent = ctrl._new_intent("scan")
        assert ctrl._historical_display(intent, plan_a) is None
        assert decode_calls == []
    finally:
        ctrl.request_close()
