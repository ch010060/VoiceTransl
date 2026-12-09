"""Unit tests for GpuPhaseGate, dynamic tail slot-stealing, and worker GPU gate wiring."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from scripts.asmr_gui_worker import _adapters
from scripts.asmr_transcribe_lib.gui_plan import build_execution_plan
from scripts.asmr_transcribe_lib.local_faster_whisper import FasterWhisperConfig
from scripts.asmr_transcribe_lib.native_faster_whisper import (
    PersistentNativeTranscriber,
    REQUIRED_CT2_MODEL_FILES,
)
from scripts.asmr_transcribe_lib.openai_compatible import OpenAICompatibleError, SAKURA_USER_PREFIX
from scripts.asmr_transcribe_lib.runtime import CancellationToken, PipelineCancelled
from scripts.asmr_transcribe_lib.translation import (
    GpuPhaseGate,
    SharedTranslationPool,
    translate_srt_to_simplified,
)


def _write_srt(path: Path, lines: list[str]) -> None:
    blocks = []
    for i, text in enumerate(lines, start=1):
        blocks.append(f"{i}\n00:00:{i:02d},000 --> 00:00:{i:02d},500\n{text}\n")
    path.write_text("\n".join(blocks), encoding="utf-8")


def _make_ct2_model_dir(project_root: Path, model: str = "large-v3") -> Path:
    model_dir = project_root / "whisper-faster" / f"faster-whisper-{model}"
    model_dir.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_CT2_MODEL_FILES:
        (model_dir / name).write_bytes(b"ok")
    return model_dir


def test_gpu_phase_gate_writer_priority_and_mutual_exclusion():
    gate = GpuPhaseGate()
    events: list[str] = []
    lock = threading.Lock()
    active_readers = 0
    max_readers = 0
    writer_active = False
    overlap_detected = False

    readers_in = threading.Barrier(3)
    release_initial_readers = threading.Event()
    writer_waiting = threading.Event()

    def initial_reader(tag: str) -> None:
        nonlocal active_readers, max_readers, overlap_detected
        with gate.shared():
            with lock:
                active_readers += 1
                max_readers = max(max_readers, active_readers)
                if writer_active:
                    overlap_detected = True
            readers_in.wait(timeout=3)
            release_initial_readers.wait(timeout=3)
            with lock:
                active_readers -= 1
                events.append(f"{tag}_done")

    def writer() -> None:
        nonlocal writer_active, overlap_detected
        readers_in.wait(timeout=3)
        writer_waiting.set()
        with gate.exclusive():
            with lock:
                writer_active = True
                if active_readers > 0:
                    overlap_detected = True
                events.append("writer_start")
            time.sleep(0.05)
            with lock:
                events.append("writer_end")
                writer_active = False

    def late_reader() -> None:
        writer_waiting.wait(timeout=3)
        # Wait until writer is queued so writer-priority must hold late_reader behind writer.
        deadline = time.monotonic() + 2.0
        while not gate.is_writer_pending_or_active() and time.monotonic() < deadline:
            time.sleep(0.005)
        release_initial_readers.set()
        with gate.shared():
            with lock:
                if writer_active:
                    overlap_detected = True
                events.append("late_reader")

    threads = [
        threading.Thread(target=initial_reader, args=("r1",)),
        threading.Thread(target=initial_reader, args=("r2",)),
        threading.Thread(target=writer),
        threading.Thread(target=late_reader),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
        assert not t.is_alive()

    assert max_readers == 2
    assert not overlap_detected
    assert events.index("writer_start") > events.index("r1_done")
    assert events.index("writer_start") > events.index("r2_done")
    assert events.index("late_reader") > events.index("writer_end")


def test_gpu_phase_gate_writer_cancellation_unblocks_readers():
    gate = GpuPhaseGate()
    token = CancellationToken()
    reader_entered = threading.Event()
    release_reader = threading.Event()
    writer_error: list[BaseException] = []
    late_reader_done = threading.Event()

    def holder() -> None:
        with gate.shared():
            reader_entered.set()
            release_reader.wait(timeout=3)

    def cancelled_writer() -> None:
        reader_entered.wait(timeout=3)
        try:
            with gate.exclusive(token):
                pass
        except BaseException as exc:
            writer_error.append(exc)

    def late_reader() -> None:
        with gate.shared():
            late_reader_done.set()

    t_holder = threading.Thread(target=holder)
    t_writer = threading.Thread(target=cancelled_writer)
    t_holder.start()
    t_writer.start()

    deadline = time.monotonic() + 2.0
    while not gate.is_writer_pending_or_active() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert gate.is_writer_pending_or_active()

    t_late = threading.Thread(target=late_reader)
    t_late.start()
    time.sleep(0.03)
    assert not late_reader_done.is_set()

    token.cancel("user_cancelled")
    t_writer.join(timeout=3)
    assert not t_writer.is_alive()
    assert len(writer_error) == 1 and isinstance(writer_error[0], PipelineCancelled)
    assert not gate.is_writer_pending_or_active()

    # Blocked late reader must unblock immediately even before holder exits.
    assert late_reader_done.wait(timeout=2.0)
    release_reader.set()
    t_holder.join(timeout=3)
    t_late.join(timeout=3)


def test_shared_pool_dynamically_steals_freed_slots_for_long_tail_file(tmp_path):
    short_a = tmp_path / "short_a.srt"
    short_b = tmp_path / "short_b.srt"
    long_c = tmp_path / "long_c.srt"
    _write_srt(short_a, ["短A1", "短A2"])
    _write_srt(short_b, ["短B1", "短B2"])
    _write_srt(long_c, [f"長C{i}" for i in range(1, 25)])  # 12 chunks of 2

    all_three_entered = threading.Barrier(3)
    short_done = threading.Event()
    lock = threading.Lock()
    long_in_flight = 0
    max_long_in_flight = 0
    translated_lines: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal long_in_flight, max_long_in_flight
        body = json.loads(request.content.decode("utf-8"))
        lines = body["messages"][-1]["content"].removeprefix(SAKURA_USER_PREFIX).splitlines()
        is_long = lines[0].startswith("長C")
        if is_long:
            # Hold chunk 0 until all 3 files have started and short files are done,
            # proving long_c entered with 1 slot and then dynamically scaled up.
            if lines[0] == "長C1":
                all_three_entered.wait(timeout=3)
                short_done.wait(timeout=3)
            with lock:
                long_in_flight += 1
                max_long_in_flight = max(max_long_in_flight, long_in_flight)
            time.sleep(0.05)
            with lock:
                long_in_flight -= 1
                translated_lines.extend(lines)
        else:
            all_three_entered.wait(timeout=3)
            time.sleep(0.01)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "\n".join(f"ZH:{line}" for line in lines)}, "finish_reason": "stop"}]
        })

    client = httpx.Client(transport=httpx.MockTransport(handler))
    pool = SharedTranslationPool(max_slots=3, client=client)
    try:
        def run_short(src: Path, dst: Path) -> None:
            translate_srt_to_simplified(
                src, dst, base_url="http://127.0.0.1:8080/v1", model="sakura",
                max_blocks=2, context_lines=2, translation_pool=pool,
            )

        with ThreadPoolExecutor(max_workers=3) as ex:
            fa = ex.submit(run_short, short_a, tmp_path / "short_a_out.srt")
            fb = ex.submit(run_short, short_b, tmp_path / "short_b_out.srt")
            fc = ex.submit(
                translate_srt_to_simplified,
                long_c, tmp_path / "long_c_out.srt",
                base_url="http://127.0.0.1:8080/v1", model="sakura",
                max_blocks=2, context_lines=2, translation_pool=pool,
            )
            fa.result()
            fb.result()
            short_done.set()
            fc.result()
    finally:
        pool.close()
        client.close()

    assert max_long_in_flight >= 2 and max_long_in_flight <= 3
    assert sorted(translated_lines) == sorted(f"長C{i}" for i in range(1, 25))
    assert pool._active_files == 0
    assert pool._active_workers == 0


def test_shared_pool_helper_failure_cleans_up_workers_and_propagates(tmp_path):
    source = tmp_path / "fail.srt"
    target = tmp_path / "fail_out.srt"
    _write_srt(source, [f"行{i}" for i in range(1, 13)])  # 6 chunks of 2

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        lines = body["messages"][-1]["content"].removeprefix(SAKURA_USER_PREFIX).splitlines()
        if "行7" in lines:
            return httpx.Response(500, text="server error")
        time.sleep(0.02)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "\n".join(f"ZH:{l}" for l in lines)}, "finish_reason": "stop"}]
        })

    client = httpx.Client(transport=httpx.MockTransport(handler))
    pool = SharedTranslationPool(max_slots=3, client=client)
    try:
        with pytest.raises(OpenAICompatibleError):
            translate_srt_to_simplified(
                source, target, base_url="http://127.0.0.1:8080/v1", model="sakura",
                max_blocks=2, max_retries=1, translation_pool=pool,
            )
    finally:
        pool.close()
        client.close()

    assert pool._active_files == 0
    assert pool._active_workers == 0
    assert not target.exists()


def test_native_transcriber_holds_gpu_gate_only_during_gpu_inference(tmp_path):
    project_root = tmp_path / "proj"
    _make_ct2_model_dir(project_root)
    audio = tmp_path / "track01.wav"
    audio.write_bytes(b"wav")
    out_srt = tmp_path / "track01.srt"

    gate = GpuPhaseGate()
    gate_states: list[tuple[str, bool]] = []

    class FakeModel:
        def __init__(self, *args, **kwargs):
            pass

    class FakePipeline:
        def __init__(self, model):
            self.model = model

        def transcribe(self, waveform, **kwargs):
            gate_states.append(("transcribe_call", gate.is_writer_pending_or_active()))

            def _gen():
                gate_states.append(("segment_yield", gate.is_writer_pending_or_active()))
                yield SimpleNamespace(
                    start=0.0,
                    end=1.0,
                    text="テスト。",
                    words=[SimpleNamespace(start=0.0, end=1.0, word="テスト。")],
                )

            return _gen(), SimpleNamespace(duration=1.0)

    def fake_decode(_path: Path):
        gate_states.append(("decode", gate.is_writer_pending_or_active()))
        # Shared reader must be able to enter while CPU decode runs.
        with gate.shared():
            pass
        return [0.0] * 16000

    transcriber = PersistentNativeTranscriber(
        project_root=project_root,
        whisper_model_cls=FakeModel,
        batched_pipeline_cls=FakePipeline,
        audio_decoder=fake_decode,
        vad_clipper=lambda _wf, _cl: [{"start": 0.0, "end": 1.0}],
        gpu_gate=gate,
    )
    try:
        transcriber(
            audio_path=audio,
            transcribe_srt_path=out_srt,
            project_root=project_root,
            config=FasterWhisperConfig(model="large-v3", language="ja", batched=True),
        )
    finally:
        transcriber.close()

    assert gate_states == [
        ("decode", False),
        ("transcribe_call", True),
        ("segment_yield", True),
    ]
    assert not gate.is_writer_pending_or_active()
    assert out_srt.exists()


def test_worker_adapters_wire_gpu_gate_only_for_full_native_serial_asr(tmp_path, monkeypatch):
    assets = tmp_path / "proj"
    _make_ct2_model_dir(assets)
    work = tmp_path / "lib" / "work1"
    work.mkdir(parents=True)
    (work / "track01.wav").write_bytes(b"wav")

    monkeypatch.setattr("scripts.asmr_transcribe_lib.openai_compatible.probe_server_slots", lambda _url: 6)

    # 1. full + native + transcribe_parallel=1 -> shared GpuPhaseGate
    plan_full = build_execution_plan(tmp_path / "lib", mode="full")
    adapters_full = _adapters(plan_full, {}, project_root=assets)
    try:
        transcriber = adapters_full["transcriber"]
        assert isinstance(transcriber, PersistentNativeTranscriber)
        assert isinstance(transcriber._gpu_gate, GpuPhaseGate)
    finally:
        adapters_full["transcriber"].close()
        adapters_full["translator"].close()

    # 2. transcribe_only + native -> no GpuPhaseGate
    plan_only = build_execution_plan(tmp_path / "lib", mode="transcribe_only")
    adapters_only = _adapters(plan_only, {}, project_root=assets)
    try:
        assert adapters_only["transcriber"]._gpu_gate is None
    finally:
        adapters_only["transcriber"].close()

    # 3. full + native + transcribe_parallel=2 -> no GpuPhaseGate (deadlock-safe)
    plan_p2 = build_execution_plan(tmp_path / "lib", mode="full", settings={"transcribe_parallel": 2})
    adapters_p2 = _adapters(plan_p2, {}, project_root=assets)
    try:
        assert adapters_p2["transcriber"]._gpu_gate is None
    finally:
        adapters_p2["transcriber"].close()
        adapters_p2["translator"].close()
