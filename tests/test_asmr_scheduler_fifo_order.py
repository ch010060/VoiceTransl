"""Unit tests for strict ordered ASR permit gate and Work-internal Flow-Shop scheduling."""
from __future__ import annotations

from pathlib import Path
import threading
import time

from scripts.asmr_transcribe_lib.gui_execution import ordered_execution_tracks, run_plan
from scripts.asmr_transcribe_lib.gui_plan import build_execution_plan
from scripts.asmr_transcribe_lib.runtime import CancellationToken


def _make_audio(path: Path, size: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * size)
    return path


def test_ordered_execution_tracks_shortest_warmup_then_lpt_within_work_boundaries(tmp_path):
    lib = tmp_path / "lib"
    # Work 1: 5 tracks of varying sizes (ascending names, worst-case tail)
    _make_audio(lib / "W1" / "01_small.flac", 50_000)      # ~0.5s
    _make_audio(lib / "W1" / "02_med1.flac", 200_000)      # ~2.0s
    _make_audio(lib / "W1" / "03_med2.flac", 400_000)      # ~4.0s
    _make_audio(lib / "W1" / "04_large.flac", 800_000)     # ~8.0s
    _make_audio(lib / "W1" / "05_giant.flac", 1_600_000)   # ~16.0s
    # Work 2: format-aware duration check (300KB mp3 ~12.5s > 300KB wav ~1.7s)
    _make_audio(lib / "W2" / "01_tiny.wav", 100_000)       # ~0.57s
    _make_audio(lib / "W2" / "02_short.wav", 300_000)      # ~1.70s
    _make_audio(lib / "W2" / "03_long.mp3", 300_000)       # ~12.5s

    plan = build_execution_plan(lib, mode="transcribe_only")
    ordered = ordered_execution_tracks(plan)
    names = [(t.task.work_name, t.task.audio_path.name) for t in ordered]

    assert names == [
        ("W1", "01_small.flac"),
        ("W1", "05_giant.flac"),
        ("W1", "04_large.flac"),
        ("W1", "03_med2.flac"),
        ("W1", "02_med1.flac"),
        ("W2", "01_tiny.wav"),
        ("W2", "03_long.mp3"),
        ("W2", "02_short.wav"),
    ]


def test_ordered_asr_gate_enforces_exact_prefetch_order_under_concurrency(tmp_path):
    lib = tmp_path / "lib"
    for name, size in [
        ("01_s.flac", 100),
        ("02_m1.flac", 300),
        ("03_m2.flac", 500),
        ("04_l.flac", 900),
        ("05_xl.flac", 1500),
        ("06_xxl.flac", 2500),
    ]:
        _make_audio(lib / "W1" / name, size)

    plan = build_execution_plan(lib, mode="transcribe_only", settings={"parallel": 6, "transcribe_parallel": 1})
    expected = [t.task.audio_path.name for t in ordered_execution_tracks(plan)]
    actual: list[str] = []
    active = 0
    max_active = 0
    lock = threading.Lock()

    def fake_asr(*, audio_path, transcribe_srt_path, **_kw):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
            actual.append(Path(audio_path).name)
        time.sleep(0.02)
        Path(transcribe_srt_path).write_text("1\n00:00:00,000 --> 00:00:01,000\nテスト。\n", encoding="utf-8")
        with lock:
            active -= 1
        return Path(transcribe_srt_path)

    outcomes = run_plan(plan, project_root=tmp_path, transcriber=fake_asr, translator=None, opencc_converter=lambda s, t: t)
    assert all(o.status == "transcribed" for o in outcomes)
    assert max_active == 1
    assert actual == expected


def test_ordered_asr_gate_handles_bypass_cancellation_and_multi_permit(tmp_path):
    lib = tmp_path / "lib"
    t1 = _make_audio(lib / "W1" / "01.flac", 100)
    t2 = _make_audio(lib / "W1" / "02.flac", 200)
    t3 = _make_audio(lib / "W1" / "03.flac", 300)
    plan = build_execution_plan(lib, mode="transcribe_only", settings={"parallel": 3, "transcribe_parallel": 1})

    # Order is [01.flac (100B), 03.flac (300B), 02.flac (200B)].
    # Mutate 03.flac during 01.flac's ASR so 03.flac fails source_changed before/at ASR; 02.flac must NOT deadlock!
    seen = []

    def fake_asr(*, audio_path, transcribe_srt_path, **_kw):
        name = Path(audio_path).name
        seen.append(name)
        if name == "01.flac":
            t3.write_bytes(b"changed-source-bytes")
        Path(transcribe_srt_path).write_text("1\n00:00:00,000 --> 00:00:01,000\nテスト。\n", encoding="utf-8")
        return Path(transcribe_srt_path)

    outcomes = run_plan(plan, project_root=tmp_path, transcriber=fake_asr, translator=None, opencc_converter=lambda s, t: t)
    by_name = {o.audio_path.name: o.status for o in outcomes}
    assert by_name["01.flac"] == "transcribed"
    assert by_name["03.flac"] in {"not_started", "failed"}
    assert by_name["02.flac"] == "transcribed"
    assert seen == ["01.flac", "02.flac"]

    # Cancellation while waiting must terminate promptly
    for p in lib.rglob("*.srt"):
        p.unlink()
    plan2 = build_execution_plan(lib, mode="transcribe_only", settings={"parallel": 3, "transcribe_parallel": 1})
    token = CancellationToken()

    def cancelling_asr(*, audio_path, transcribe_srt_path, **_kw):
        token.cancel("run_cancelled")
        Path(transcribe_srt_path).write_text("1\n00:00:00,000 --> 00:00:01,000\nテスト。\n", encoding="utf-8")
        return Path(transcribe_srt_path)

    outcomes2 = run_plan(plan2, project_root=tmp_path, transcriber=cancelling_asr, translator=None,
                         opencc_converter=lambda s, t: t, cancel_token=token)
    assert any(o.status in {"cancelled", "not_started"} for o in outcomes2)


def test_ordered_asr_gate_preserves_order_with_multiple_permits_and_native_transcriber(tmp_path):
    from types import SimpleNamespace
    from scripts.asmr_transcribe_lib.gui_execution import _OrderedAsrGate
    from scripts.asmr_transcribe_lib.native_faster_whisper import (
        PersistentNativeTranscriber,
        REQUIRED_CT2_MODEL_FILES,
    )

    # 1. Direct gate test: with permits=2, B arriving before A must still wait for A, then both run concurrently.
    gate = _OrderedAsrGate(["A", "B"], permits=2)
    token = CancellationToken()
    entered: list[str] = []
    b_waiting = threading.Event()
    both_active = threading.Barrier(2)

    def run_b():
        b_waiting.set()
        gate.acquire("B", token)
        try:
            entered.append("B")
            both_active.wait(timeout=3)
        finally:
            gate.release()

    def run_a():
        b_waiting.wait(timeout=3)
        time.sleep(0.03)
        gate.acquire("A", token)
        try:
            entered.append("A")
            both_active.wait(timeout=3)
        finally:
            gate.release()

    tb = threading.Thread(target=run_b)
    ta = threading.Thread(target=run_a)
    tb.start()
    ta.start()
    ta.join(timeout=5)
    tb.join(timeout=5)
    assert entered == ["A", "B"]

    # 2. PersistentNativeTranscriber with transcribe_parallel=2 still dispatches strictly in prefetch_paths order.
    project_root = tmp_path / "proj"
    model_dir = project_root / "whisper-faster" / "faster-whisper-large-v3"
    model_dir.mkdir(parents=True)
    for fname in REQUIRED_CT2_MODEL_FILES:
        (model_dir / fname).write_bytes(b"ok")

    lib = tmp_path / "lib"
    for name, size in [("01_s.flac", 100), ("02_m.flac", 400), ("03_l.flac", 900), ("04_xl.flac", 1600)]:
        _make_audio(lib / "W1" / name, size)
    plan = build_execution_plan(lib, mode="transcribe_only", settings={"parallel": 4, "transcribe_parallel": 2})
    ordered = ordered_execution_tracks(plan)
    prefetch_paths = [t.task.audio_path for t in ordered]
    decoded: list[str] = []
    transcribed: list[str] = []

    class FakeModel:
        def __init__(self, *args, **kwargs):
            pass

    class FakePipeline:
        def __init__(self, model):
            self.model = model

        def transcribe(self, waveform, **kwargs):
            transcribed.append(waveform["name"])
            time.sleep(0.02)
            seg = SimpleNamespace(
                start=0.0,
                end=1.0,
                text="テスト。",
                words=[SimpleNamespace(start=0.0, end=1.0, word="テスト。")],
            )
            return iter([seg]), SimpleNamespace(duration=1.0)

    def fake_decode(path: Path):
        decoded.append(path.name)
        return {"name": path.name}

    transcriber = PersistentNativeTranscriber(
        project_root=project_root,
        prefetch_paths=prefetch_paths,
        whisper_model_cls=FakeModel,
        batched_pipeline_cls=FakePipeline,
        audio_decoder=fake_decode,
        vad_clipper=lambda _wf, _cl: [{"start": 0.0, "end": 1.0}],
    )
    try:
        outcomes = run_plan(
            plan,
            project_root=project_root,
            transcriber=transcriber,
            translator=None,
            opencc_converter=lambda s, t: t,
        )
    finally:
        transcriber.close()

    expected_names = [p.name for p in prefetch_paths]
    assert all(o.status == "transcribed" for o in outcomes)
    assert transcribed == expected_names
    assert decoded == expected_names  # zero duplicate/cancelled CPU decodes from prefetch misses

