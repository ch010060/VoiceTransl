"""Tests for ASR checkpoint persistence and interrupted-run provenance discovery."""
from __future__ import annotations

from collections import Counter
import io
import json
from pathlib import Path
from uuid import uuid4

import pytest

from scripts.asmr_gui.controller import Controller
from scripts.asmr_transcribe_lib.gui_execution import CancellationToken, PipelineEvent, run_plan
from scripts.asmr_transcribe_lib.gui_plan import PlanRejected, build_execution_plan
from scripts.asmr_transcribe_lib.gui_plan_io import save_plan
from scripts.asmr_transcribe_lib.gui_protocol import ProtocolError
from scripts.asmr_transcribe_lib.gui_results import (
    RunStore,
    atomic_json,
    discover_interrupted_provenance,
    read_json,
    resume_provenance,
)

SRT = "1\n00:00:00,000 --> 00:00:01,000\nSynthetic line\n\n"
CORRECTED_SRT = "1\n00:00:00,000 --> 00:00:01,000\nCorrected line\n"


def _make_library(root: Path, tracks=("Work/Track01.wav",)) -> Path:
    for rel in tracks:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"RIFFsynthetic" + rel.encode("utf-8"))
    return root


def _copy_srt(source: Path, target: Path) -> Path:
    target.write_bytes(source.read_bytes())
    return target


def test_full_mode_asr_checkpoint_survives_translation_cancel_and_correction(tmp_path):
    root = _make_library(tmp_path / "library")
    project_root = tmp_path / "project"
    (project_root / "config").mkdir(parents=True)
    (project_root / "config" / "asmr_transcript_corrections.json").write_text(
        json.dumps({"rules": [{"wrong": "Synthetic", "correct": "Corrected"}]}),
        encoding="utf-8",
    )

    plan = build_execution_plan(root, skip_existing_subtitles=True)
    run_id = str(uuid4())
    run_dir = tmp_path / "state" / "runs" / run_id
    save_plan(plan, run_dir / "plan.json")
    store = RunStore(run_dir, run_id, plan, io.StringIO())
    store.start()
    token = CancellationToken()

    def asr(*, transcribe_srt_path, **kwargs):
        transcribe_srt_path.write_text(SRT, encoding="utf-8")
        return transcribe_srt_path

    def cancel_in_translation(source, target):
        token.cancel("run_cancelled")
        token.checkpoint()
        return _copy_srt(source, target)

    outcomes = run_plan(
        plan,
        project_root=project_root,
        transcriber=asr,
        translator=cancel_in_translation,
        opencc_converter=_copy_srt,
        observer=store.observer,
        cancel_token=token,
    )
    result = store.finish(outcomes)
    assert result["outcome"] == "cancelled"
    assert outcomes[0].status == "cancelled"
    assert plan.tracks[0].task.transcribe_srt_path.read_text(encoding="utf-8") == CORRECTED_SRT
    assert (run_dir / "asr_checkpoints.json").is_file()

    # Checkpoint matches post-correction bytes and certifies ASR reuse on resume.
    proofs = resume_provenance(run_dir, run_id, plan.plan_hash)
    assert len(proofs) == 1
    assert proofs[0].output_type == "transcription"

    resumed_plan = build_execution_plan(root, provenance=proofs, skip_existing_subtitles=True)
    assert resumed_plan.executable
    assert resumed_plan.tracks[0].verification == "verified"

    calls = Counter()
    events: list[PipelineEvent] = []

    def forbidden_asr(**kwargs):
        calls["asr"] += 1
        raise AssertionError("resumed track should reuse verified ASR checkpoint")

    def translate(source, target):
        calls["translate"] += 1
        return _copy_srt(source, target)

    resumed_id = str(uuid4())
    resumed_dir = tmp_path / "state" / "runs" / resumed_id
    save_plan(resumed_plan, resumed_dir / "plan.json")
    resumed_store = RunStore(resumed_dir, resumed_id, resumed_plan, io.StringIO())
    resumed_store.start()

    def observer(event):
        events.append(event)
        resumed_store.observer(event)

    resumed_outcomes = run_plan(
        resumed_plan,
        project_root=project_root,
        transcriber=forbidden_asr,
        translator=translate,
        opencc_converter=_copy_srt,
        observer=observer,
    )
    resumed_result = resumed_store.finish(resumed_outcomes)
    assert resumed_result["outcome"] == "completed"
    assert calls["asr"] == 0 and calls["translate"] == 1
    assert any(e.event == "asr_reused" for e in events)
    assert resumed_plan.tracks[0].task.final_srt_path.read_text(encoding="utf-8") == CORRECTED_SRT


@pytest.mark.parametrize("tamper", ["transcript", "audio", "settings"])
def test_asr_checkpoint_rejects_tampered_or_stale_artifacts(tmp_path, tamper):
    root = _make_library(tmp_path / "library")
    plan = build_execution_plan(root, skip_existing_subtitles=True)
    run_id = str(uuid4())
    run_dir = tmp_path / "state" / "runs" / run_id
    save_plan(plan, run_dir / "plan.json")
    store = RunStore(run_dir, run_id, plan, io.StringIO())
    store.start()
    token = CancellationToken()

    def asr(*, transcribe_srt_path, **kwargs):
        transcribe_srt_path.write_text(SRT, encoding="utf-8")
        return transcribe_srt_path

    def cancel_in_translation(source, target):
        token.cancel("run_cancelled")
        token.checkpoint()
        return _copy_srt(source, target)

    outcomes = run_plan(
        plan,
        project_root=tmp_path,
        transcriber=asr,
        translator=cancel_in_translation,
        opencc_converter=_copy_srt,
        observer=store.observer,
        cancel_token=token,
    )
    store.finish(outcomes)

    settings = None
    if tamper == "transcript":
        plan.tracks[0].task.transcribe_srt_path.write_text(
            "1\n00:00:00,000 --> 00:00:01,000\nTampered line\n\n", encoding="utf-8"
        )
    elif tamper == "audio":
        plan.tracks[0].task.audio_path.write_bytes(b"RIFFchanged_audio_bytes")
    elif tamper == "settings":
        settings = {"transcribe_model": "medium"}

    proofs = resume_provenance(run_dir, run_id, plan.plan_hash)
    if tamper in {"transcript", "audio"}:
        assert proofs == ()
    else:
        assert len(proofs) == 1

    next_plan = build_execution_plan(root, settings=settings, provenance=proofs, skip_existing_subtitles=True)
    assert not next_plan.executable
    assert any(issue.code == "UNVERIFIED_LEGACY" for issue in next_plan.issues)
    with pytest.raises(PlanRejected):
        next_plan.assert_ready()


def test_corrupt_asr_checkpoint_identity_fails_closed(tmp_path):
    root = _make_library(tmp_path / "library")
    plan = build_execution_plan(root, skip_existing_subtitles=True)
    run_id = str(uuid4())
    run_dir = tmp_path / "state" / "runs" / run_id
    save_plan(plan, run_dir / "plan.json")
    store = RunStore(run_dir, run_id, plan, io.StringIO())
    store.start()
    token = CancellationToken()

    def asr(*, transcribe_srt_path, **kwargs):
        transcribe_srt_path.write_text(SRT, encoding="utf-8")
        return transcribe_srt_path

    def cancel_in_translation(source, target):
        token.cancel("run_cancelled")
        token.checkpoint()
        return _copy_srt(source, target)

    outcomes = run_plan(
        plan,
        project_root=tmp_path,
        transcriber=asr,
        translator=cancel_in_translation,
        opencc_converter=_copy_srt,
        observer=store.observer,
        cancel_token=token,
    )
    store.finish(outcomes)

    cp = read_json(run_dir / "asr_checkpoints.json")
    cp["plan_hash"] = "0" * 64
    atomic_json(run_dir / "asr_checkpoints.json", cp)

    with pytest.raises(ProtocolError):
        resume_provenance(run_dir, run_id, plan.plan_hash)
    # Disk discovery must safely skip corrupt runs without crashing or granting trust.
    assert discover_interrupted_provenance(tmp_path / "state", root) == ()


def test_discover_interrupted_provenance_handles_crash_and_ignores_completed_or_foreign(tmp_path):
    root = _make_library(tmp_path / "library")
    state_root = tmp_path / "state"

    # 1. Hard-crashed run (no result.json, ASR checkpoint persisted).
    plan = build_execution_plan(root, skip_existing_subtitles=True)
    run_id = str(uuid4())
    run_dir = state_root / "runs" / run_id
    save_plan(plan, run_dir / "plan.json")
    store = RunStore(run_dir, run_id, plan, io.StringIO())
    store.start()
    track = plan.tracks[0]
    store.observer(PipelineEvent("track_queued", track.track_id, status="queued"))
    store.observer(PipelineEvent("track_started", track.track_id, status="running"))
    track.task.transcribe_srt_path.write_text(SRT, encoding="utf-8")
    store.observer(PipelineEvent("asr_completed", track.track_id, "asr", "running"))
    store._readable.close(wait=True)
    assert not (run_dir / "result.json").exists()

    discovered = discover_interrupted_provenance(state_root, root)
    assert len(discovered) == 1
    assert discovered[0].output_type == "transcription"

    # Fresh Controller with empty _trusted_runs discovers the interrupted ASR checkpoint.
    controller = Controller(state_root=state_root)
    try:
        controller.root = str(root)
        intent = controller._new_intent("scan")
        assert discovered[0] in controller._provenance(intent)
        verified_plan = build_execution_plan(root, provenance=controller._provenance(intent), skip_existing_subtitles=True)
        assert verified_plan.executable and verified_plan.tracks[0].verification == "verified"
    finally:
        controller.request_close()

    # 2. Completed run in another state_root must NOT grant trust via interrupted discovery.
    completed_root = _make_library(tmp_path / "completed_library")
    completed_state = tmp_path / "completed_state"
    completed_plan = build_execution_plan(completed_root, skip_existing_subtitles=True)
    completed_id = str(uuid4())
    completed_dir = completed_state / "runs" / completed_id
    save_plan(completed_plan, completed_dir / "plan.json")
    completed_store = RunStore(completed_dir, completed_id, completed_plan, io.StringIO())
    completed_store.start()

    def write_asr(*, transcribe_srt_path, **kwargs):
        transcribe_srt_path.write_text(SRT, encoding="utf-8")
        return transcribe_srt_path

    completed_outcomes = run_plan(
        completed_plan,
        project_root=tmp_path,
        transcriber=write_asr,
        translator=_copy_srt,
        opencc_converter=_copy_srt,
        observer=completed_store.observer,
    )
    completed_res = completed_store.finish(completed_outcomes)
    assert completed_res["outcome"] == "completed"
    assert discover_interrupted_provenance(completed_state, completed_root) == ()
