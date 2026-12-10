"""Unit and widget tests for translation_progress protocol, ProgressDelegate, and batch progress bar."""
from __future__ import annotations

import io
import json
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from PyQt6.QtCore import QRect
from PyQt6.QtGui import QPainter, QPixmap
from PyQt6.QtWidgets import QApplication, QStyleOptionViewItem

from scripts.asmr_gui.controller import Controller
from scripts.asmr_gui.delegates import ProgressDelegate
from scripts.asmr_gui.run_model import RunModel
from scripts.asmr_gui.tree_model import ROLE_NODE, WorkTrackModel
from scripts.asmr_gui.window import BatchWindow
from scripts.asmr_transcribe_lib.gui_execution import run_plan
from scripts.asmr_transcribe_lib.gui_plan import build_execution_plan
from scripts.asmr_transcribe_lib.gui_protocol import JSONLDecoder, ProtocolError, validate_event
from scripts.asmr_transcribe_lib.gui_results import RunStore
from scripts.asmr_transcribe_lib.openai_compatible import SAKURA_USER_PREFIX
from scripts.asmr_transcribe_lib.translation import SharedTranslationPool, translate_srt_to_simplified

SRT = "1\n00:00:00,000 --> 00:00:01,000\n台詞一\n\n2\n00:00:01,000 --> 00:00:02,000\n台詞二\n\n"


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def test_protocol_validates_translation_progress_and_rejects_invalid():
    run_id = str(uuid4())
    work_id = str(uuid4())
    track_id = str(uuid4())
    base = {
        "schema_version": "1.0",
        "event": "translation_progress",
        "run_id": run_id,
        "seq": 3,
        "emitted_at": "2026-12-09T14:00:00.000Z",
        "elapsed_ms": 200,
        "work_id": work_id,
        "track_id": track_id,
        "track_revision": 3,
        "stage": "translation",
        "status": "running",
        "payload": {"reported_ratio": 0.5, "completed_chunks": 2, "total_chunks": 4},
    }
    validate_event(base, run_id)

    for bad_payload in (
        {"reported_ratio": 1.2, "completed_chunks": 2, "total_chunks": 4},
        {"reported_ratio": 0.5, "completed_chunks": 5, "total_chunks": 4},
        {"reported_ratio": 0.0, "completed_chunks": 0, "total_chunks": 0},
        {"reported_ratio": float("nan"), "completed_chunks": 1, "total_chunks": 4},
        {"reported_ratio": True, "completed_chunks": 1, "total_chunks": 4},
    ):
        bad = {**base, "payload": bad_payload}
        with pytest.raises(ProtocolError, match="translation progress"):
            validate_event(bad, run_id)


def test_translate_srt_and_run_plan_emit_monotonic_translation_progress(tmp_path):
    # 1. Direct translate_srt_to_simplified progress callback with SharedTranslationPool
    src = tmp_path / "src.srt"
    dst = tmp_path / "dst.srt"
    blocks = [f"{i}\n00:00:{i:02d},000 --> 00:00:{i:02d},500\n原文{i}\n" for i in range(1, 9)]
    src.write_text("\n".join(blocks), encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        lines = body["messages"][-1]["content"].removeprefix(SAKURA_USER_PREFIX).splitlines()
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "\n".join(f"ZH:{l}" for l in lines)}, "finish_reason": "stop"}]
        })

    reports: list[tuple[int, int]] = []
    client = httpx.Client(transport=httpx.MockTransport(handler))
    pool = SharedTranslationPool(max_slots=2, client=client)
    try:
        translate_srt_to_simplified(
            src, dst, base_url="http://127.0.0.1:8080/v1", model="sakura",
            max_blocks=2, translation_pool=pool,
            progress_callback=lambda done, total: reports.append((done, total)),
        )
    finally:
        pool.close()
        client.close()

    assert reports[0] == (0, 4)
    assert sorted(done for done, _ in reports) == [0, 1, 2, 3, 4]
    assert all(total == 4 for _, total in reports)

    # 2. End-to-end run_plan -> RunStore -> JSONLDecoder
    lib = tmp_path / "lib"
    audio = lib / "RJ001" / "track01.wav"
    audio.parent.mkdir(parents=True)
    audio.write_bytes(b"wav")
    plan = build_execution_plan(lib, mode="full", settings={"parallel": 1})
    stream = io.StringIO()
    store = RunStore(tmp_path / "run", str(uuid4()), plan, stream)
    store.emit("worker_ready", status="ready", payload={"protocol": "1.0", "containment_ready": True})
    store.start()

    def fake_asr(*, transcribe_srt_path, **kwargs):
        transcribe_srt_path.write_text(SRT, encoding="utf-8")
        return transcribe_srt_path

    def fake_translator(source, target, *, progress_callback=None):
        if progress_callback:
            progress_callback(0, 3)
            progress_callback(2, 3)
            progress_callback(1, 3)  # out-of-order callback must be ignored by monotonic guard
            progress_callback(3, 3)
        target.write_bytes(Path(source).read_bytes())
        return target

    def fake_opencc(source, target):
        target.write_bytes(Path(source).read_bytes())
        return target

    results = run_plan(
        plan, project_root=tmp_path, transcriber=fake_asr,
        translator=fake_translator, opencc_converter=fake_opencc, observer=store.observer,
    )
    store.finish(results)

    events = JSONLDecoder(store.run_id).feed(stream.getvalue().encode("utf-8"))
    tr_events = [e for e in events if e["event"] == "translation_progress"]
    assert len(tr_events) >= 2
    dones = [e["payload"]["completed_chunks"] for e in tr_events]
    assert dones == sorted(dones)
    assert dones[0] == 0 and dones[-1] == 3
    assert "台詞" not in stream.getvalue()


def test_gui_progress_model_delegate_and_batch_progress_bar(app, tmp_path):
    lib = tmp_path / "lib"
    for name in ("RJ001/01.wav", "RJ001/02.wav"):
        p = lib / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"wav")
    plan = build_execution_plan(lib, mode="full")
    model = RunModel()
    tree = WorkTrackModel(model)
    run_id = str(uuid4())
    model.begin_run(plan, run_id)
    t1, t2 = plan.planned_tracks[0], plan.planned_tracks[1]

    def send(track, name, rev, *, stage=None, status="running", elapsed_ms=1000, payload=None):
        model.apply_event({
            "event": name, "run_id": run_id, "work_id": track.work_id, "track_id": track.track_id,
            "track_revision": rev, "stage": stage, "status": status, "elapsed_ms": elapsed_ms,
            "payload": payload or {},
        })

    model.apply_event({"event": "run_started", "run_id": run_id, "work_id": None, "track_id": None,
                       "track_revision": None, "stage": None, "status": "running", "elapsed_ms": 0, "payload": {}})

    # Waiting state distinguishes itself from active translation
    send(t1, "track_started", 1, status="running", elapsed_ms=100)
    send(t1, "stage_changed", 2, stage="waiting_asr", elapsed_ms=200, payload={"progress_mode": "indeterminate"})
    idx1 = tree.index_for_id(t1.track_id, 2)
    assert idx1.data(ROLE_NODE)["progress"]["waiting"] is True
    assert idx1.data(ROLE_NODE)["progress"]["caption"] == "排隊中"

    # Translation progress switches from indeterminate to reported chunk progress
    send(t1, "stage_changed", 3, stage="translation", elapsed_ms=1000, payload={"progress_mode": "indeterminate"})
    assert idx1.data(ROLE_NODE)["progress"]["mode"] == "indeterminate"
    send(t1, "translation_progress", 4, stage="translation", elapsed_ms=2000,
         payload={"reported_ratio": 0.5, "completed_chunks": 4, "total_chunks": 8})
    node1 = idx1.data(ROLE_NODE)
    assert node1["progress"]["mode"] == "reported"
    assert node1["progress"]["ratio"] == 0.5
    assert node1["progress"]["caption"] == "翻譯 4/8 (50%)"

    # Stage change to opencc clears translation ratio cleanly
    send(t1, "stage_changed", 5, stage="opencc", elapsed_ms=3000, payload={"progress_mode": "indeterminate"})
    assert model.tracks[t1.track_id].ratio is None
    assert model.tracks[t1.track_id].progress_counts is None

    # Terminal completion updates Work percentage and concise Track caption
    send(t1, "track_finished", 6, status="success", elapsed_ms=4000, payload={"outcome": "success"})
    assert idx1.data(ROLE_NODE)["progress"]["caption"] == "100%"
    work_idx = tree.index_for_id(t1.work_id, 2)
    assert work_idx.data(ROLE_NODE)["progress"]["caption"] == "1 / 2 · 50%"

    # Paint every progress mode via ProgressDelegate without error
    delegate = ProgressDelegate()
    pixmap = QPixmap(260, 32)
    painter = QPainter(pixmap)
    opt = QStyleOptionViewItem()
    opt.rect = QRect(0, 0, 260, 32)
    for idx in (work_idx, idx1, tree.index_for_id(t2.track_id, 2)):
        delegate.paint(painter, opt, idx)
    painter.end()

    # BatchWindow overall progress bar & elapsed display
    ctrl = Controller(state_root=tmp_path / "state", project_root=tmp_path)
    window = BatchWindow(ctrl)
    try:
        ctrl.run_model.begin_run(plan, run_id)
        ctrl.run_model.apply_event({"event": "run_started", "run_id": run_id, "work_id": None, "track_id": None,
                                    "track_revision": None, "stage": None, "status": "running", "elapsed_ms": 0, "payload": {}})
        ctrl.run_model.apply_event({
            "event": "track_finished", "run_id": run_id, "work_id": t1.work_id, "track_id": t1.track_id,
            "track_revision": 1, "stage": None, "status": "success", "elapsed_ms": 5000,
            "payload": {"outcome": "success"},
        })
        ctrl.run_model.apply_event({"event": "run_finished", "run_id": run_id, "work_id": None, "track_id": None,
                                    "track_revision": None, "stage": None, "status": "completed", "elapsed_ms": 65000, "payload": {}})
        window._sync()
        assert window.batch_progress.maximum() == 2
        assert window.batch_progress.value() == 1
        assert "1 / 2" in window.batch_progress.format() and "50%" in window.batch_progress.format()
        assert window.batch_elapsed_label.text() == "耗時 01:05"
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_reconciliation_preserves_latest_worker_offset_after_interruption(app, tmp_path):
    lib = tmp_path / "lib"
    for name in ("RJ001/01.wav", "RJ001/02.wav"):
        p = lib / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"wav")
    plan = build_execution_plan(lib, mode="full")
    model = RunModel()
    run_id = str(uuid4())
    model.begin_run(plan, run_id)
    t1, t2 = plan.planned_tracks[0], plan.planned_tracks[1]

    model.apply_event({"event": "run_started", "run_id": run_id, "work_id": None, "track_id": None,
                       "track_revision": None, "stage": None, "status": "running", "elapsed_ms": 0, "payload": {}})
    model.apply_event({"event": "track_finished", "run_id": run_id, "work_id": t1.work_id, "track_id": t1.track_id,
                       "track_revision": 1, "stage": None, "status": "success", "elapsed_ms": 10_000,
                       "payload": {"outcome": "success"}})
    # Later heartbeat/progress arrives at 120s before worker crashes without run_finished
    model.apply_event({"event": "heartbeat", "run_id": run_id, "work_id": None, "track_id": None,
                       "track_revision": None, "stage": None, "status": None, "elapsed_ms": 120_000, "payload": {}})
    model.apply_reconciliation({
        "run_id": run_id, "plan_hash": plan.plan_hash,
        "tracks": {t1.track_id: {"work_id": t1.work_id, "revision": 1, "status": "success", "ended_ms": 10_000}},
        "missing_track_ids": [t2.track_id],
    })
    assert model.batch_elapsed() == 120.0


def test_live_aggregate_work_and_batch_progress_tracks_asr_and_translation(app, tmp_path):
    lib = tmp_path / "lib"
    for name in ("RJ001/01.wav", "RJ001/02.wav"):
        p = lib / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"RIFF" + name.encode("utf-8"))

    # 1. Full mode: ASR and translation progress smoothly advance Work & Batch bars without inflating resolved count.
    plan = build_execution_plan(lib, mode="full")
    ctrl = Controller(state_root=tmp_path / "state", project_root=tmp_path)
    window = BatchWindow(ctrl)
    try:
        run_id = str(uuid4())
        ctrl.run_model.begin_run(plan, run_id)
        t1, t2 = plan.planned_tracks[0], plan.planned_tracks[1]

        def send(track, name, rev, *, stage=None, status="running", elapsed_ms=1000, payload=None):
            ctrl.run_model.apply_event({
                "event": name, "run_id": run_id, "work_id": track.work_id, "track_id": track.track_id,
                "track_revision": rev, "stage": stage, "status": status, "elapsed_ms": elapsed_ms,
                "payload": payload or {},
            })

        send(t1, "track_started", 1, status="running", elapsed_ms=100)
        send(t1, "asr_progress", 2, stage="asr", elapsed_ms=2000,
             payload={"reported_ratio": 0.5, "current_audio_s": 50.0, "total_audio_s": 100.0, "source": "native_ct2_segment"})
        window._sync()
        work_summary = ctrl.run_model.work_summary(t1.work_id)
        assert work_summary["resolved"] == 0
        assert 0.10 < work_summary["progress"]["ratio"] < 0.15
        assert work_summary["progress"]["caption"] == "0 / 2 · 11%"
        assert window.batch_progress.value() == 0 and window.batch_progress.maximum() == 2
        assert window.batch_progress.ratio() == pytest.approx(0.1125, abs=1e-3)
        assert "0 / 2 軌 · 11%" in window.batch_progress.format()

        send(t1, "translation_progress", 3, stage="translation", elapsed_ms=5000,
             payload={"reported_ratio": 0.5, "completed_chunks": 4, "total_chunks": 8})
        window._sync()
        work_summary = ctrl.run_model.work_summary(t1.work_id)
        assert work_summary["progress"]["caption"] == "0 / 2 · 36%"
        assert "0 / 2 軌 · 36%" in window.batch_progress.format()

        # Even if both tracks reach finalize, incomplete Work/Batch strictly cap at 99% (never 100%).
        send(t1, "stage_changed", 4, stage="finalize", elapsed_ms=6000, payload={"progress_mode": "indeterminate"})
        send(t2, "track_started", 1, status="running", elapsed_ms=6100)
        send(t2, "stage_changed", 2, stage="finalize", elapsed_ms=6200, payload={"progress_mode": "indeterminate"})
        window._sync()
        assert ctrl.run_model.work_summary(t1.work_id)["progress"]["ratio"] <= 0.99
        assert window.batch_progress.ratio() <= 0.99
        assert "100%" not in window.batch_progress.format()
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()

    # 2. transcribe_only mode: ASR ratio maps directly across 0..95% of each track.
    plan_tr = build_execution_plan(lib, mode="transcribe_only")
    model_tr = RunModel()
    run_id_tr = str(uuid4())
    model_tr.begin_run(plan_tr, run_id_tr)
    t1 = plan_tr.planned_tracks[0]
    model_tr.apply_event({
        "event": "asr_progress", "run_id": run_id_tr, "work_id": t1.work_id, "track_id": t1.track_id,
        "track_revision": 1, "stage": "asr", "status": "running", "elapsed_ms": 1000,
        "payload": {"reported_ratio": 0.5, "current_audio_s": 50.0, "total_audio_s": 100.0, "source": "native_ct2_segment"},
    })
    assert model_tr.work_summary(t1.work_id)["progress"]["caption"] == "0 / 2 · 24%"


