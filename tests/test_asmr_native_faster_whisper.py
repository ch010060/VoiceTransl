"""Unit and integration tests for persistent in-process CTranslate2 (native) ASR backend."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time

import numpy as np
import pytest

from scripts.asmr_gui.health import probe_asr
from scripts.asmr_gui.settings import default_settings
from scripts.asmr_gui_worker import _adapters
from scripts.asmr_transcribe_lib.gui_plan import build_execution_plan, validate_srt
from scripts.asmr_transcribe_lib.gui_preflight import preflight
from scripts.asmr_transcribe_lib.gui_protocol import ProtocolError, validate_event
from scripts.asmr_transcribe_lib.local_faster_whisper import FasterWhisperConfig
from scripts.asmr_transcribe_lib.native_faster_whisper import (
    PersistentNativeTranscriber,
    REQUIRED_CT2_MODEL_FILES,
    find_silero_v4_onnx,
    resolve_local_ct2_model_dir,
    segments_to_srt_xxl_style,
    silero_v4_speech_clips,
)
from scripts.asmr_transcribe_lib.runtime import CancellationToken, PipelineCancelled


@dataclass
class _Word:
    start: float
    end: float
    word: str


@dataclass
class _Segment:
    start: float
    end: float
    text: str
    words: list[_Word] | None = None


def _make_ct2_model_dir(root: Path, name: str = "faster-whisper-large-v3") -> Path:
    model_dir = root / "whisper-faster" / name
    model_dir.mkdir(parents=True, exist_ok=True)
    for filename in REQUIRED_CT2_MODEL_FILES:
        (model_dir / filename).write_bytes(b"ct2-placeholder")
    return model_dir


def test_resolve_local_ct2_model_dir_and_silero_v4(tmp_path):
    assert resolve_local_ct2_model_dir(tmp_path, "faster-whisper-large-v3") is None
    model_dir = _make_ct2_model_dir(tmp_path)
    assert resolve_local_ct2_model_dir(tmp_path, "faster-whisper-large-v3") == model_dir
    assert resolve_local_ct2_model_dir(tmp_path, "large-v3") == model_dir
    assert resolve_local_ct2_model_dir(tmp_path, str(model_dir)) == model_dir

    # Missing one required file must fail closed.
    (model_dir / "model.bin").unlink()
    assert resolve_local_ct2_model_dir(tmp_path, "faster-whisper-large-v3") is None

    assert find_silero_v4_onnx(tmp_path) is None
    onnx = tmp_path / "Faster-Whisper-XXL" / "_xxl_data" / "faster_whisper" / "assets" / "silero_vad.onnx"
    onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.write_bytes(b"fake-onnx")
    assert find_silero_v4_onnx(tmp_path) == onnx


def test_silero_v4_speech_clips_splits_long_speech_and_handles_empty():
    class FakeSession:
        def __init__(self, probs):
            self._probs = iter(probs)

        def run(self, _outputs, inputs):
            p = next(self._probs, 0.0)
            return np.array([[p]], dtype=np.float32), inputs["h"], inputs["c"]

    assert silero_v4_speech_clips(np.zeros(0, dtype=np.float32), FakeSession([])) == []

    # 35 seconds of continuous speech at 16 kHz (~365 windows of 1536 samples) must split under 30s.
    audio = np.zeros(16000 * 35, dtype=np.float32)
    clips = silero_v4_speech_clips(audio, FakeSession([0.9] * 400), max_speech_s=20.0)
    assert len(clips) >= 2
    assert all(0.0 <= c["start"] < c["end"] <= 35.0 for c in clips)
    assert all((c["end"] - c["start"]) <= 29.5 + 1e-6 for c in clips)


def test_segments_to_srt_xxl_style_splits_sentences_gaps_and_guards_monotonicity(tmp_path):
    segs = [
        _Segment(
            0.0,
            6.5,
            "こんにちは。お元気ですか？はい",
            words=[
                _Word(0.5, 1.0, "こんに"),
                _Word(1.0, 1.4, "ちは。"),
                _Word(1.5, 2.0, "お元気"),
                _Word(2.0, 2.4, "ですか？"),
                # Backward word timestamp followed by a >3s gap
                _Word(2.2, 2.2, "はい"),
                _Word(5.6, 6.2, "次です"),
            ],
        ),
    ]
    srt = segments_to_srt_xxl_style(segs, max_gap=3.0)
    out = tmp_path / "out.srt"
    out.write_text(srt, encoding="utf-8")
    validate_srt(out)
    assert "こんにちは。" in srt
    assert "お元気ですか？" in srt
    assert "はい" in srt
    assert "次です" in srt
    assert srt.count(" --> ") == 4


def test_persistent_native_transcriber_loads_once_prefetches_and_reports_progress(tmp_path):
    _make_ct2_model_dir(tmp_path)
    tracks = [tmp_path / f"track_{i}.wav" for i in range(3)]
    for t in tracks:
        t.write_bytes(b"audio")

    model_inits = []
    batched_calls = []
    decode_calls = []
    decode_lock = threading.Lock()

    class FakeModel:
        def __init__(self, model_path, **kwargs):
            model_inits.append((model_path, kwargs))

        def transcribe(self, waveform, **kwargs):
            return iter([_Segment(0.0, 1.0, "順次。")]), None

    class FakePipeline:
        def __init__(self, model):
            self.model = model

        def transcribe(self, waveform, **kwargs):
            batched_calls.append(kwargs)
            return iter([
                _Segment(0.0, 1.0, "一行目。", [_Word(0.0, 1.0, "一行目。")]),
                _Segment(1.2, 2.0, "二行目。", [_Word(1.2, 2.0, "二行目。")]),
            ]), None

    def fake_decode(path: Path):
        with decode_lock:
            decode_calls.append(path.name)
        return np.zeros(16000 * 2, dtype=np.float32)

    def fake_vad(_waveform, _chunk):
        return [{"start": 0.0, "end": 2.0}]

    transcriber = PersistentNativeTranscriber(
        project_root=tmp_path,
        prefetch_paths=tracks,
        whisper_model_cls=FakeModel,
        batched_pipeline_cls=FakePipeline,
        audio_decoder=fake_decode,
        vad_clipper=fake_vad,
    )
    config = FasterWhisperConfig(
        model="faster-whisper-large-v3",
        language="ja",
        compute_type="float16",
        batched=True,
        batch_size=12,
        sentence=True,
        chunk_length=20,
        initial_prompt="prompt",
        reprompt=True,
    )
    progress_events = []
    try:
        for i, audio in enumerate(tracks):
            srt = tmp_path / f"track_{i}-transcribe.srt"
            produced = transcriber(
                audio_path=audio,
                transcribe_srt_path=srt,
                project_root=tmp_path,
                config=config,
                transcription_progress_callback=lambda r, c, t: progress_events.append((r, c, t)),
            )
            assert produced == srt
            validate_srt(srt)
    finally:
        transcriber.close()

    # Model initialized strictly once with local_files_only=True.
    assert len(model_inits) == 1
    assert model_inits[0][1]["local_files_only"] is True
    assert model_inits[0][1]["compute_type"] == "float16"

    # Batched kwargs align with verified Silero v4 + without_timestamps + patience=2.0 config.
    assert len(batched_calls) == 3
    assert batched_calls[0]["batch_size"] == 12
    assert batched_calls[0]["beam_size"] == 5
    assert batched_calls[0]["patience"] == 2.0
    assert batched_calls[0]["without_timestamps"] is True
    assert batched_calls[0]["word_timestamps"] is True
    assert batched_calls[0]["vad_filter"] is False
    assert batched_calls[0]["clip_timestamps"] == [{"start": 0.0, "end": 2.0}]

    # Every track decoded once (no redundant re-decode on prefetch hit).
    assert sorted(decode_calls) == ["track_0.wav", "track_1.wav", "track_2.wav"]
    assert any(r == 1.0 for r, _c, _t in progress_events)


def test_persistent_native_transcriber_silent_vad_fallback_and_sequential_mode(tmp_path):
    _make_ct2_model_dir(tmp_path)
    audio = tmp_path / "quiet.wav"
    audio.write_bytes(b"audio")
    seen_batched = []
    seen_seq = []

    class FakeModel:
        def __init__(self, *_a, **_kw):
            pass

        def transcribe(self, _w, **kwargs):
            seen_seq.append(kwargs)
            return iter([_Segment(0.0, 1.5, "静かな声。")]), None

    class FakePipeline:
        def __init__(self, _m):
            pass

        def transcribe(self, _w, **kwargs):
            seen_batched.append(kwargs)
            return iter([_Segment(0.0, 1.5, "静かな声。")]), None

    transcriber = PersistentNativeTranscriber(
        project_root=tmp_path,
        whisper_model_cls=FakeModel,
        batched_pipeline_cls=FakePipeline,
        audio_decoder=lambda _p: np.zeros(16000 * 55, dtype=np.float32),
        vad_clipper=lambda _w, _c: [],  # 0 VAD clips must cover full waveform in bounded windows
    )
    try:
        batched_cfg = FasterWhisperConfig(model="faster-whisper-large-v3", language="ja", batched=True, batch_size=12, chunk_length=20)
        out1 = transcriber(audio_path=audio, transcribe_srt_path=tmp_path / "b.srt", project_root=tmp_path, config=batched_cfg)
        validate_srt(out1)
        assert seen_batched[0]["clip_timestamps"] == [
            {"start": 0.0, "end": 20.0},
            {"start": 20.0, "end": 40.0},
            {"start": 40.0, "end": 55.0},
        ]

        seq_cfg = FasterWhisperConfig(model="faster-whisper-large-v3", language="ja", batched=False)
        out2 = transcriber(audio_path=audio, transcribe_srt_path=tmp_path / "s.srt", project_root=tmp_path, config=seq_cfg)
        validate_srt(out2)
        assert len(seen_seq) == 1
    finally:
        transcriber.close()


def test_cli_native_backend_uses_persistent_transcriber_and_closes(tmp_path, monkeypatch):
    from scripts.asmr_transcribe_lib import cli

    work = tmp_path / "lib" / "work1"
    work.mkdir(parents=True)
    audio = work / "track01.wav"
    audio.write_bytes(b"wav")
    model_dir = _make_ct2_model_dir(tmp_path / "proj")
    events = []

    class FakeNative:
        def __init__(self, *, project_root, prefetch_paths=(), **_kw):
            events.append(("init", len(prefetch_paths)))

        def __call__(self, *, audio_path, transcribe_srt_path, **_kw):
            events.append(("call", Path(audio_path).name))
            Path(transcribe_srt_path).write_text("1\n00:00:00,000 --> 00:00:01,000\nテスト。\n", encoding="utf-8")
            return Path(transcribe_srt_path)

        def close(self):
            events.append(("close", None))

    monkeypatch.setattr(cli, "resolve_local_ct2_model_dir", lambda _root, _model: model_dir)
    monkeypatch.setattr(cli, "preflight_faster_whisper", lambda *_a, **_kw: pytest.fail("native CLI must not require xxl exe"))
    monkeypatch.setattr(cli, "PersistentNativeTranscriber", FakeNative)

    exit_code = cli.main(["--path", str(tmp_path / "lib"), "--execute", "--transcribe_only", "--transcribe_backend", "native"])
    assert exit_code == 0
    assert events == [("init", 1), ("call", "track01.wav"), ("close", None)]


def test_persistent_native_transcriber_cancellation_leaves_no_partial_srt(tmp_path):
    _make_ct2_model_dir(tmp_path)
    audio = tmp_path / "cancel.wav"
    audio.write_bytes(b"audio")
    token = CancellationToken()

    class FakeModel:
        def __init__(self, *_a, **_kw):
            pass

    class FakePipeline:
        def __init__(self, _m):
            pass

        def transcribe(self, _w, **_kw):
            def gen():
                yield _Segment(0.0, 1.0, "一段目。")
                token.cancel("run_cancelled")
                yield _Segment(1.0, 2.0, "二段目。")
            return gen(), None

    transcriber = PersistentNativeTranscriber(
        project_root=tmp_path,
        cancel_token=token,
        whisper_model_cls=FakeModel,
        batched_pipeline_cls=FakePipeline,
        audio_decoder=lambda _p: np.zeros(16000 * 2, dtype=np.float32),
        vad_clipper=lambda _w, _c: [{"start": 0.0, "end": 2.0}],
    )
    target = tmp_path / "cancel-transcribe.srt"
    try:
        with pytest.raises(PipelineCancelled):
            transcriber(
                audio_path=audio,
                transcribe_srt_path=target,
                project_root=tmp_path,
                config=FasterWhisperConfig(model="faster-whisper-large-v3", language="ja", batched=True, batch_size=12, chunk_length=20),
            )
    finally:
        transcriber.close()
    assert not target.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_gui_defaults_preflight_health_worker_and_protocol_support_native(tmp_path):
    # 1. Defaults match between GUI SettingsDialog and ExecutionPlan
    assert default_settings()["transcribe_backend"] == "native"
    work = tmp_path / "lib" / "work1"
    work.mkdir(parents=True)
    (work / "track01.wav").write_bytes(b"wav")
    plan = build_execution_plan(tmp_path / "lib", mode="transcribe_only")
    assert plan.settings["transcribe_backend"] == "native"

    # 2. Preflight & Health fail closed without CT2 model, and pass WITHOUT xxl exe once CT2 model exists
    assets = tmp_path / "proj"
    assets.mkdir()
    missing = preflight(plan, assets, runtime_probe=lambda: True)
    assert not missing["asr"]["available"] and missing["asr"]["error_code"] == "ASR_LOCAL_MODEL_MISSING"
    assert probe_asr(default_settings(), assets)["error_code"] == "ASR_LOCAL_MODEL_MISSING"

    _make_ct2_model_dir(assets)
    ok = preflight(plan, assets, runtime_probe=lambda: True)
    assert ok["available"] and ok["asr"]["backend"] == "native"
    assert probe_asr(default_settings(), assets)["available"] is True

    # 3. Worker adapter returns PersistentNativeTranscriber for native
    adapters = _adapters(plan, {}, project_root=assets)
    try:
        assert isinstance(adapters["transcriber"], PersistentNativeTranscriber)
    finally:
        adapters["transcriber"].close()

    # 4. Protocol accepts native_ct2_segment progress source and rejects bogus sources
    run_id = "11111111-1111-4111-8111-111111111111"
    base_event = {
        "schema_version": "1.0",
        "event": "asr_progress",
        "run_id": run_id,
        "seq": 2,
        "emitted_at": "2026-12-09T12:00:00.000Z",
        "elapsed_ms": 100,
        "work_id": "22222222-2222-4222-8222-222222222222",
        "track_id": "33333333-3333-4333-8333-333333333333",
        "track_revision": 2,
        "stage": "asr",
        "status": "running",
        "payload": {"reported_ratio": 0.5, "current_audio_s": 5.0, "total_audio_s": 10.0, "source": "native_ct2_segment"},
    }
    validate_event(base_event, run_id)
    bad = {**base_event, "payload": {**base_event["payload"], "source": "unknown_source"}}
    with pytest.raises(ProtocolError):
        validate_event(bad, run_id)


def test_persistent_native_transcriber_multi_batch_emits_monotonic_progress_per_batch(tmp_path):
    _make_ct2_model_dir(tmp_path)
    audio = tmp_path / "long.wav"
    audio.write_bytes(b"audio")

    class _Info:
        language = "ja"

    seen_calls = []

    class FakeModel:
        def __init__(self, *_a, **_kw):
            pass

    class FakePipeline:
        def __init__(self, _m):
            pass

        def transcribe(self, _waveform, **kwargs):
            seen_calls.append(kwargs)
            clips = kwargs["clip_timestamps"]
            # Emit one segment near start and one near end of each clip batch.
            segs = [
                _Segment(c["start"] + 0.5, c["end"] - 0.5, f"台詞{int(c['start'])}。")
                for c in clips
            ]
            return iter(segs), _Info()

    clips = [
        {"start": 0.0, "end": 20.0},
        {"start": 20.0, "end": 40.0},
        {"start": 40.0, "end": 60.0},
        {"start": 60.0, "end": 80.0},
        {"start": 80.0, "end": 100.0},
    ]
    transcriber = PersistentNativeTranscriber(
        project_root=tmp_path,
        whisper_model_cls=FakeModel,
        batched_pipeline_cls=FakePipeline,
        audio_decoder=lambda _p: np.zeros(16000 * 100, dtype=np.float32),
        vad_clipper=lambda _w, _c: clips,
    )
    reported = []
    try:
        cfg = FasterWhisperConfig(
            model="faster-whisper-large-v3",
            language=None,  # Also verify detected language locks from batch 1 onto batches 2..3
            batched=True,
            batch_size=2,
            chunk_length=20,
        )
        out = transcriber(
            audio_path=audio,
            transcribe_srt_path=tmp_path / "long-transcribe.srt",
            project_root=tmp_path,
            config=cfg,
            transcription_progress_callback=lambda r, c, t: reported.append((round(r, 2), round(c, 1), round(t, 1))),
        )
        validate_srt(out)
    finally:
        transcriber.close()

    assert [len(c["clip_timestamps"]) for c in seen_calls] == [2, 2, 1]
    assert seen_calls[0].get("language") is None
    assert seen_calls[1].get("language") == "ja"
    assert seen_calls[2].get("language") == "ja"
    # Immediate batch-end progress updates: 40%, 80%, 100% (strictly monotonic, no duplicate 100%).
    assert reported == [(0.4, 40.0, 100.0), (0.8, 80.0, 100.0), (1.0, 100.0, 100.0)]

