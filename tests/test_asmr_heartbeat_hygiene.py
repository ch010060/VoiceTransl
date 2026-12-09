"""Regression tests ensuring 1 Hz heartbeats avoid rewriting/fsyncing state.json while keeping reconciliation intact."""
from __future__ import annotations

import io
from uuid import uuid4

from scripts.asmr_transcribe_lib.gui_execution import TrackOutcome
from scripts.asmr_transcribe_lib.gui_plan import build_execution_plan
from scripts.asmr_transcribe_lib.gui_results import RunStore, reconcile_run


def test_heartbeat_skips_state_rewrite_and_fsync_but_finish_reconciles_cleanly(tmp_path, monkeypatch):
    lib = tmp_path / "lib"
    work = lib / "work1"
    work.mkdir(parents=True)
    audio = work / "01.wav"
    audio.write_bytes(b"wav")
    plan = build_execution_plan(lib, mode="transcribe_only")

    run_id = str(uuid4())
    run_dir = tmp_path / "state" / "runs" / run_id
    stream = io.StringIO()
    store = RunStore(run_dir, run_id, plan, stream)
    store.start()

    save_calls = []
    orig_save = store._save_state

    def count_save():
        save_calls.append(1)
        return orig_save()

    monkeypatch.setattr(store, "_save_state", count_save)

    # Emit 5 heartbeats using heartbeat_metrics(): must trigger 0 state.json rewrites!
    for _ in range(5):
        last_seq, active = store.heartbeat_metrics()
        assert active == 0
        store.emit("heartbeat", payload={"last_seq": last_seq, "active_count": active})
    assert save_calls == []

    # Finish normally: must persist state.json with final seq and reconcile with 0 warnings!
    track = plan.planned_tracks[0]
    srt = track.task.transcribe_srt_path
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nテスト。\n", encoding="utf-8")
    from scripts.asmr_transcribe_lib.runtime import PipelineEvent

    store.observer(PipelineEvent("track_queued", track.track_id, status="queued"))
    store.observer(PipelineEvent("track_started", track.track_id, status="running"))
    store.observer(PipelineEvent("track_finished", track.track_id, status="transcribed", reason="transcribe_complete"))
    result = store.finish([TrackOutcome("transcribed", "transcribe_complete", audio, srt, track.track_id)])
    assert result["exit_code"] == 0 and len(save_calls) >= 1

    reconciled = reconcile_run(run_dir, run_id, plan.plan_hash, exit_code=0)
    assert reconciled["outcome"] == "completed"
    assert reconciled["warnings"] == []
