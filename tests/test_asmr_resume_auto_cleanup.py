"""Tests for automatic interrupted-residual cleanup and 1-click resume after stop."""
from __future__ import annotations

from collections import Counter
import io
import os
from pathlib import Path
from uuid import uuid4

import pytest

from scripts.asmr_gui.controller import Controller
from scripts.asmr_transcribe_lib.gui_execution import CancellationToken, PipelineEvent, run_plan
from scripts.asmr_transcribe_lib.gui_ownership import NamespaceLease, OwnershipConflict
from scripts.asmr_transcribe_lib.gui_plan import PlanRejected, build_execution_plan
from scripts.asmr_transcribe_lib.gui_plan_io import save_plan
from scripts.asmr_transcribe_lib.gui_results import (
    RunStore,
    cleanup_interrupted_residuals,
    resume_provenance,
)

SRT = "1\n00:00:00,000 --> 00:00:01,000\nSynthetic line\n\n"
PARTIAL_SRT = "1\n00:00:00,000 --> 00:00:01,000\nPartial translation\n\n"


def _make_library(root: Path, tracks=("Work/Track01.wav", "Work/Track02.wav")) -> Path:
    for idx, rel in enumerate(tracks, start=1):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"RIFFsynthetic" + bytes([idx]) * (32 * idx) + rel.encode("utf-8"))
    return root


def _copy_srt(source: Path, target: Path) -> Path:
    target.write_bytes(source.read_bytes())
    return target


def test_direct_restart_after_stop_auto_cleans_residuals_and_reuses_asr(tmp_path):
    root = _make_library(tmp_path / "library")
    state_root = tmp_path / "state"
    settings = {"parallel": 1}
    initial_plan = build_execution_plan(root, settings=settings, skip_existing_subtitles=True)

    run_id = str(uuid4())
    run_dir = state_root / "runs" / run_id
    save_plan(initial_plan, run_dir / "plan.json")
    store = RunStore(run_dir, run_id, initial_plan, io.StringIO())
    store.start()
    token = CancellationToken()

    # Track 1 finishes completely; Track 2 finishes ASR, leaves partial translate + tmp, then cancels.
    t1, t2 = initial_plan.tracks[0], initial_plan.tracks[1]

    def asr(*, audio_path, transcribe_srt_path, **kwargs):
        transcribe_srt_path.write_text(SRT, encoding="utf-8")
        return transcribe_srt_path

    def translate(source, target):
        if source == t2.task.transcribe_srt_path:
            target.write_text(PARTIAL_SRT, encoding="utf-8")
            target.with_name(target.name + ".tmp").write_text("incomplete", encoding="utf-8")
            token.cancel("run_cancelled")
            token.checkpoint()
        return _copy_srt(source, target)

    outcomes = run_plan(
        initial_plan,
        project_root=tmp_path,
        transcriber=asr,
        translator=translate,
        opencc_converter=_copy_srt,
        observer=store.observer,
        cancel_token=token,
    )
    result = store.finish(outcomes)
    assert result["outcome"] == "cancelled"
    assert t1.task.final_srt_path.is_file()
    assert t2.task.transcribe_srt_path.is_file()
    assert t2.task.translate_srt_path.is_file()
    assert t2.task.translate_srt_path.with_name(t2.task.translate_srt_path.name + ".tmp").is_file()

    # Simulate same-session Controller right after Stop: catalog is still the pre-run
    # plan and _trusted_runs has the stopped run. User clicks Start directly (no rescan).
    controller = Controller(state_root=state_root)
    try:
        controller.root = str(root)
        controller.settings = dict(settings)
        controller.run_model.load_plan(initial_plan)
        controller._trusted_runs.append((run_dir, run_id, initial_plan.plan_hash, str(root)))
        resumed_plan = controller._freeze(controller._new_intent("run"))
    finally:
        controller.request_close()

    assert resumed_plan is not None and resumed_plan.executable
    assert not t2.task.translate_srt_path.exists()
    assert not t2.task.translate_srt_path.with_name(t2.task.translate_srt_path.name + ".tmp").exists()
    assert t2.task.transcribe_srt_path.is_file()

    by_id = {track.track_id: track for track in resumed_plan.tracks}
    assert by_id[t1.track_id].task.action == "skip"
    assert by_id[t2.track_id].task.action == "process"
    assert by_id[t2.track_id].verification == "verified"

    calls = Counter()

    def forbidden_asr(**kwargs):
        calls["asr"] += 1
        raise AssertionError("ASR must be skipped via verified checkpoint")

    def finish_translate(source, target):
        calls["translate"] += 1
        return _copy_srt(source, target)

    run2_id = str(uuid4())
    run2_dir = state_root / "runs" / run2_id
    save_plan(resumed_plan, run2_dir / "plan.json")
    store2 = RunStore(run2_dir, run2_id, resumed_plan, io.StringIO())
    store2.start()
    outcomes2 = run_plan(
        resumed_plan,
        project_root=tmp_path,
        transcriber=forbidden_asr,
        translator=finish_translate,
        opencc_converter=_copy_srt,
        observer=store2.observer,
    )
    res2 = store2.finish(outcomes2)
    assert res2["outcome"] == "completed"
    assert calls["asr"] == 0 and calls["translate"] == 1
    assert t1.task.final_srt_path.is_file() and t2.task.final_srt_path.is_file()


def test_reopen_after_hard_crash_auto_cleans_owned_residuals_on_start(tmp_path):
    root = _make_library(tmp_path / "library")
    state_root = tmp_path / "state"
    initial_plan = build_execution_plan(root, skip_existing_subtitles=True)
    t1, t2 = initial_plan.tracks[0], initial_plan.tracks[1]

    # Simulate hard crash (no result.json):
    # - Track 1 completed ASR (checkpoint saved) and wrote partial translate + tmp.
    # - Track 2 was still running ASR and left unverified partial transcribe + tmp.
    run_id = str(uuid4())
    run_dir = state_root / "runs" / run_id
    save_plan(initial_plan, run_dir / "plan.json")
    store = RunStore(run_dir, run_id, initial_plan, io.StringIO())
    store.start()
    for track in (t1, t2):
        store.observer(PipelineEvent("track_queued", track.track_id, status="queued"))
        store.observer(PipelineEvent("track_started", track.track_id, status="running"))
    t1.task.transcribe_srt_path.write_text(SRT, encoding="utf-8")
    store.observer(PipelineEvent("asr_completed", t1.track_id, "asr", "running"))
    t1.task.translate_srt_path.write_text(PARTIAL_SRT, encoding="utf-8")
    t1.task.final_srt_path.with_name(t1.task.final_srt_path.name + ".tmp").write_text("partial", encoding="utf-8")
    t2.task.transcribe_srt_path.write_text("corrupt partial", encoding="utf-8")
    t2.task.transcribe_srt_path.with_name(t2.task.transcribe_srt_path.name + ".tmp").write_text("tmp", encoding="utf-8")
    store._readable.close(wait=True)

    # Fresh Controller (empty _trusted_runs), simulating GUI restart.
    controller = Controller(state_root=state_root)
    try:
        controller.root = str(root)
        scan_intent = controller._new_intent("scan")
        proofs = controller._provenance(scan_intent)
        scanned_plan = build_execution_plan(root, provenance=proofs, skip_existing_subtitles=True)
        # Read-only scan still reports UNVERIFIED_LEGACY without mutating disk.
        assert any(issue.code == "UNVERIFIED_LEGACY" for issue in scanned_plan.issues)
        assert t1.task.translate_srt_path.is_file()
        assert t2.task.transcribe_srt_path.is_file()

        controller.run_model.load_plan(scanned_plan)
        frozen = controller._freeze(controller._new_intent("run"))
    finally:
        controller.request_close()

    assert frozen is not None and frozen.executable
    assert t1.task.transcribe_srt_path.is_file()  # Verified ASR checkpoint preserved.
    assert not t1.task.translate_srt_path.exists()
    assert not t1.task.final_srt_path.with_name(t1.task.final_srt_path.name + ".tmp").exists()
    assert not t2.task.transcribe_srt_path.exists()
    assert not t2.task.transcribe_srt_path.with_name(t2.task.transcribe_srt_path.name + ".tmp").exists()
    by_id = {track.track_id: track for track in frozen.tracks}
    assert by_id[t1.track_id].verification == "verified"
    assert by_id[t2.track_id].verification == "fresh"


def test_settings_change_after_interrupt_cleans_incompatible_checkpoint(tmp_path):
    root = _make_library(tmp_path / "library", tracks=("Work/Track01.wav",))
    state_root = tmp_path / "state"
    plan1 = build_execution_plan(root, settings={"transcribe_model": "large-v2"}, skip_existing_subtitles=True)
    run_id = str(uuid4())
    run_dir = state_root / "runs" / run_id
    save_plan(plan1, run_dir / "plan.json")
    store = RunStore(run_dir, run_id, plan1, io.StringIO())
    store.start()
    t1 = plan1.tracks[0]
    store.observer(PipelineEvent("track_queued", t1.track_id, status="queued"))
    store.observer(PipelineEvent("track_started", t1.track_id, status="running"))
    t1.task.transcribe_srt_path.write_text(SRT, encoding="utf-8")
    store.observer(PipelineEvent("asr_completed", t1.track_id, "asr", "running"))
    store._readable.close(wait=True)

    controller = Controller(state_root=state_root)
    try:
        controller.root = str(root)
        controller.settings = {"transcribe_model": "medium"}
        scanned = build_execution_plan(root, settings=controller.settings, skip_existing_subtitles=True)
        assert any(i.code == "UNVERIFIED_LEGACY" for i in scanned.issues)
        controller.run_model.load_plan(scanned)
        frozen = controller._freeze(controller._new_intent("run"))
    finally:
        controller.request_close()

    assert frozen is not None and frozen.executable
    assert not t1.task.transcribe_srt_path.exists()


def test_security_boundaries_preserve_foreign_not_started_unselected_and_newer_completed(tmp_path):
    root = _make_library(
        tmp_path / "library",
        tracks=("WorkA/Track01.wav", "WorkA/Track02.wav", "WorkB/Track03.wav"),
    )
    state_root = tmp_path / "state"
    plan = build_execution_plan(root, skip_existing_subtitles=True)
    by_name = {t.task.audio_path.name: t for t in plan.tracks}
    t1, t2, t3 = by_name["Track01.wav"], by_name["Track02.wav"], by_name["Track03.wav"]

    # 1. No prior run: foreign unreceipted file is NEVER removed and still blocks Start.
    foreign = t1.task.transcribe_srt_path
    foreign.write_text(SRT, encoding="utf-8")
    assert cleanup_interrupted_residuals(state_root, root) == []
    assert foreign.is_file()
    foreign.unlink()

    # 2. Interrupted run where Track01 was cancelled, Track02 was not_started, Track03 (WorkB) was cancelled.
    run1_id = str(uuid4())
    run1_dir = state_root / "runs" / run1_id
    save_plan(plan, run1_dir / "plan.json")
    store1 = RunStore(run1_dir, run1_id, plan, io.StringIO())
    store1.start()
    for t in (t1, t2, t3):
        store1.observer(PipelineEvent("track_queued", t.track_id, status="queued"))
    store1.observer(PipelineEvent("track_started", t1.track_id, status="running"))
    store1.observer(PipelineEvent("track_started", t3.track_id, status="running"))
    store1.observer(PipelineEvent("track_cancelled", t1.track_id, "asr", "cancelled", reason="run_cancelled"))
    store1.observer(PipelineEvent("track_not_started", t2.track_id, None, "not_started", reason="run_cancelled"))
    store1.observer(PipelineEvent("track_cancelled", t3.track_id, "asr", "cancelled", reason="run_cancelled"))
    store1._readable.close(wait=True)

    # Drop files on all three tracks:
    t1.task.translate_srt_path.write_text(PARTIAL_SRT, encoding="utf-8")
    t2.task.transcribe_srt_path.write_text(SRT, encoding="utf-8")  # Foreign on not_started track!
    t3.task.translate_srt_path.write_text(PARTIAL_SRT, encoding="utf-8")  # Unselected WorkB!

    work_a_id = t1.work_id
    removed = cleanup_interrupted_residuals(state_root, root, selected_work_ids=(work_a_id,))
    assert removed == [t1.task.translate_srt_path]
    assert not t1.task.translate_srt_path.exists()
    assert t2.task.transcribe_srt_path.is_file()  # Never touch not_started track!
    assert t3.task.translate_srt_path.is_file()  # Never touch unselected WorkB!

    # Controller._freeze must still reject Track02's foreign unreceipted file.
    controller = Controller(state_root=state_root)
    try:
        controller.root = str(root)
        scanned = build_execution_plan(root, selected_work_ids=(work_a_id,), skip_existing_subtitles=True)
        controller.run_model.load_plan(scanned)
        controller.run_model.selected_work_ids = {work_a_id}
        with pytest.raises(PlanRejected) as exc_info:
            controller._freeze(controller._new_intent("run"))
        assert any(i.code == "UNVERIFIED_LEGACY" for i in exc_info.value.issues)
        assert t2.task.transcribe_srt_path.is_file()
    finally:
        controller.request_close()
    t2.task.transcribe_srt_path.unlink()

    # 3. Newer completed transcribe_only run for WorkB settles Track03 so older run1 never deletes its output.
    work_b_id = t3.work_id
    t3.task.translate_srt_path.unlink()
    plan2 = build_execution_plan(root, mode="transcribe_only", selected_work_ids=(work_b_id,), skip_existing_subtitles=True)
    run2_id = str(uuid4())
    run2_dir = state_root / "runs" / run2_id
    save_plan(plan2, run2_dir / "plan.json")
    store2 = RunStore(run2_dir, run2_id, plan2, io.StringIO())
    store2.start()
    outcomes2 = run_plan(
        plan2,
        project_root=tmp_path,
        transcriber=lambda *, transcribe_srt_path, **kw: (transcribe_srt_path.write_text(SRT, encoding="utf-8") and transcribe_srt_path) or transcribe_srt_path,
        translator=None,
        opencc_converter=_copy_srt,
        observer=store2.observer,
    )
    res2 = store2.finish(outcomes2)
    assert res2["outcome"] == "completed"
    # Ensure run2_dir mtime is strictly newer than run1_dir even on coarse filesystems.
    newer_ns = run1_dir.stat().st_mtime_ns + 2_000_000_000
    os.utime(run2_dir, ns=(newer_ns, newer_ns))

    assert t3.task.transcribe_srt_path.is_file()
    assert cleanup_interrupted_residuals(state_root, root, selected_work_ids=(work_b_id,)) == []
    assert t3.task.transcribe_srt_path.is_file()


def test_direct_restart_still_rejects_external_audio_change_without_mutating(tmp_path):
    root = _make_library(tmp_path / "library", tracks=("Work/Track01.wav",))
    state_root = tmp_path / "state"
    initial_plan = build_execution_plan(root, skip_existing_subtitles=True)
    t1 = initial_plan.tracks[0]

    run_id = str(uuid4())
    run_dir = state_root / "runs" / run_id
    save_plan(initial_plan, run_dir / "plan.json")
    store = RunStore(run_dir, run_id, initial_plan, io.StringIO())
    store.start()
    store.observer(PipelineEvent("track_queued", t1.track_id, status="queued"))
    store.observer(PipelineEvent("track_started", t1.track_id, status="running"))
    store.observer(PipelineEvent("track_cancelled", t1.track_id, "asr", "cancelled", reason="run_cancelled"))
    store._readable.close(wait=True)

    # Leave an owned residual, then externally tamper with the audio file.
    residual = t1.task.translate_srt_path
    residual.write_text(PARTIAL_SRT, encoding="utf-8")
    t1.task.audio_path.write_bytes(b"RIFFexternally_modified_audio")

    controller = Controller(state_root=state_root)
    try:
        controller.root = str(root)
        controller.run_model.load_plan(initial_plan)
        controller._trusted_runs.append((run_dir, run_id, initial_plan.plan_hash, str(root)))
        with pytest.raises(ValueError, match="rescan required"):
            controller._freeze(controller._new_intent("run"))
    finally:
        controller.request_close()

    # Must reject BEFORE deleting anything!
    assert residual.is_file()


@pytest.mark.skipif(os.name != "nt", reason="Windows NamespaceLease enforcement")
def test_cleanup_blocked_when_live_namespace_lease_is_active(tmp_path):
    root = _make_library(tmp_path / "library", tracks=("Work/Track01.wav",))
    state_root = tmp_path / "state"
    plan = build_execution_plan(root, skip_existing_subtitles=True)
    t1 = plan.tracks[0]

    # Simulate a live worker in another GUI instance: run is in "running" state and holds NamespaceLease.
    live_run_id = str(uuid4())
    live_dir = state_root / "runs" / live_run_id
    save_plan(plan, live_dir / "plan.json")
    store = RunStore(live_dir, live_run_id, plan, io.StringIO())
    store.start()
    store.observer(PipelineEvent("track_queued", t1.track_id, status="queued"))
    store.observer(PipelineEvent("track_started", t1.track_id, status="running"))
    store._readable.close(wait=True)

    in_progress = t1.task.translate_srt_path
    in_progress.write_text(PARTIAL_SRT, encoding="utf-8")

    live_lease = NamespaceLease(state_root, live_run_id, "Local\\VoiceTransl-live-" + live_run_id, plan)
    live_lease.acquire()
    try:
        # Direct helper must skip unsettled runs and leave in-progress outputs untouched.
        assert cleanup_interrupted_residuals(state_root, root) == []
        assert in_progress.is_file()

        # Second GUI instance clicking Start must fail with OwnershipConflict before deleting anything.
        controller = Controller(state_root=state_root)
        try:
            controller.root = str(root)
            scanned = build_execution_plan(root, skip_existing_subtitles=True)
            controller.run_model.load_plan(scanned)
            with pytest.raises(OwnershipConflict):
                controller._freeze(controller._new_intent("run"))
        finally:
            controller.request_close()
        assert in_progress.is_file()
    finally:
        live_lease.settle(cleanup_verified=True)


def test_cleanup_protects_other_tracks_final_outputs_and_rejects_namespace_collision(tmp_path):
    root = _make_library(tmp_path / "library", tracks=("Work/A.wav",))
    state_root = tmp_path / "state"
    plan1 = build_execution_plan(root, skip_existing_subtitles=True)
    track_a = plan1.tracks[0]

    # Interrupted run processed A.wav and was cancelled.
    run_id = str(uuid4())
    run_dir = state_root / "runs" / run_id
    save_plan(plan1, run_dir / "plan.json")
    store = RunStore(run_dir, run_id, plan1, io.StringIO())
    store.start()
    store.observer(PipelineEvent("track_queued", track_a.track_id, status="queued"))
    store.observer(PipelineEvent("track_started", track_a.track_id, status="running"))
    store.observer(PipelineEvent("track_cancelled", track_a.track_id, "asr", "cancelled", reason="run_cancelled"))
    store._readable.close(wait=True)

    # Library subsequently gains A-transcribe.wav and its final subtitle A-transcribe.srt.
    other_audio = root / "Work" / "A-transcribe.wav"
    other_audio.write_bytes(b"RIFFother_audio_track_payload")
    other_final_srt = root / "Work" / "A-transcribe.srt"
    other_final_srt.write_text(SRT, encoding="utf-8")
    original_bytes = other_final_srt.read_bytes()

    # 1. Direct helper without current_plan still protects sibling audio's final .srt.
    assert cleanup_interrupted_residuals(state_root, root) == []
    assert other_final_srt.read_bytes() == original_bytes

    # 2. Direct helper with current_plan also protects it.
    colliding_plan = build_execution_plan(root, skip_existing_subtitles=True)
    assert any(issue.code == "OUTPUT_NAMESPACE_COLLISION" for issue in colliding_plan.issues)
    assert cleanup_interrupted_residuals(state_root, root, current_plan=colliding_plan) == []
    assert other_final_srt.read_bytes() == original_bytes

    # 3. Controller._freeze rejects OUTPUT_NAMESPACE_COLLISION before running cleanup.
    controller = Controller(state_root=state_root)
    try:
        controller.root = str(root)
        controller.run_model.load_plan(colliding_plan)
        with pytest.raises(PlanRejected) as exc_info:
            controller._freeze(controller._new_intent("run"))
        assert any(issue.code == "OUTPUT_NAMESPACE_COLLISION" for issue in exc_info.value.issues)
    finally:
        controller.request_close()
    assert other_final_srt.read_bytes() == original_bytes


def test_transcribe_only_duplicate_dependency_allows_cleaning_rep_residual(tmp_path):
    root = _make_library(tmp_path / "library", tracks=("Work/a/Track.wav", "Work/b/Track.wav"))
    state_root = tmp_path / "state"
    plan1 = build_execution_plan(root, mode="transcribe_only", skip_existing_subtitles=True)
    rep = next(t for t in plan1.tracks if t.task.action == "process")
    dup = next(t for t in plan1.tracks if t.task.action == "copy_duplicate_audio_subtitle")
    assert dup.dependencies == (rep.track_id,)
    assert dup.task.existing_subtitle_path == rep.task.transcribe_srt_path

    # Representative was cancelled mid-ASR leaving an unverified/incomplete -transcribe.srt.
    run_id = str(uuid4())
    run_dir = state_root / "runs" / run_id
    save_plan(plan1, run_dir / "plan.json")
    store = RunStore(run_dir, run_id, plan1, io.StringIO())
    store.start()
    store.observer(PipelineEvent("track_queued", rep.track_id, status="queued"))
    store.observer(PipelineEvent("track_queued", dup.track_id, status="queued"))
    store.observer(PipelineEvent("track_started", rep.track_id, status="running"))
    rep.task.transcribe_srt_path.write_text("corrupt incomplete transcript", encoding="utf-8")
    store.observer(PipelineEvent("track_cancelled", rep.track_id, "asr", "cancelled", reason="run_cancelled"))
    store.observer(PipelineEvent("track_not_started", dup.track_id, None, "not_started", reason="run_cancelled"))
    store._readable.close(wait=True)

    controller = Controller(state_root=state_root)
    try:
        controller.root = str(root)
        controller.mode = "transcribe_only"
        scanned = build_execution_plan(root, mode="transcribe_only", skip_existing_subtitles=True)
        assert any(issue.code == "UNVERIFIED_LEGACY" for issue in scanned.issues)
        controller.run_model.load_plan(scanned)
        frozen = controller._freeze(controller._new_intent("run"))
    finally:
        controller.request_close()

    assert frozen is not None and frozen.executable
    assert not rep.task.transcribe_srt_path.exists()


