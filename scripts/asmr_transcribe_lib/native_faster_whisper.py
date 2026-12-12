"""Persistent in-process faster-whisper (CTranslate2) backend with Silero v4 VAD and CPU prefetch."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
import os
from pathlib import Path
import threading
import time
from typing import Any
from uuid import uuid4

from .local_faster_whisper import (
    FasterWhisperConfig,
    GUI_MODEL_PREFIX,
    find_faster_whisper_model_dir,
    resolve_faster_whisper_model_arg,
)

REQUIRED_CT2_MODEL_FILES = (
    "config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.json",
    "preprocessor_config.json",
)
_SENTENCE_ENDINGS = tuple("。！？!?…")
_DEFAULT_VAD_THRESHOLD = 0.45
_DEFAULT_MIN_SPEECH_MS = 250
_DEFAULT_MIN_SILENCE_MS = 3000
_DEFAULT_SPEECH_PAD_MS = 900
_DEFAULT_VAD_WINDOW = 1536
_PROGRESS_MIN_INTERVAL_S = 0.75


def resolve_local_ct2_model_dir(project_root: Path | str, model: str) -> Path | None:
    """Resolve an existing local CTranslate2 Whisper model directory without network access."""
    candidate = Path(model)
    if candidate.is_absolute():
        return candidate if _is_valid_ct2_dir(candidate) else None
    root = Path(project_root)
    model_dir = find_faster_whisper_model_dir(root)
    base = model_dir if model_dir is not None else root / "whisper-faster"
    folder = base / (GUI_MODEL_PREFIX + resolve_faster_whisper_model_arg(model))
    return folder if _is_valid_ct2_dir(folder) else None


def _is_valid_ct2_dir(path: Path) -> bool:
    return path.is_dir() and all(
        (path / name).is_file() and (path / name).stat().st_size > 0
        for name in REQUIRED_CT2_MODEL_FILES
    )


def find_silero_v4_onnx(project_root: Path | str) -> Path | None:
    """Locate a project-local Silero v4 ONNX model (avoids Silero v5 dropping whispered ASMR)."""
    root = Path(project_root)
    candidates = (
        root / "Faster-Whisper-XXL" / "_xxl_data" / "faster_whisper" / "assets" / "silero_vad.onnx",
        root / "Faster-Whisper-XXL" / "_xxl_data" / "faster_whisper" / "assets" / "silero_v4" / "files" / "silero_vad.onnx",
        root / "whisper-faster" / "silero_vad_v4.onnx",
    )
    for path in candidates:
        if path.is_file() and path.stat().st_size > 0:
            return path
    return None


def _create_silero_v4_session(onnx_path: Path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.log_severity_level = 4
    return ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"], sess_options=options)


def silero_v4_speech_clips(
    audio,
    session,
    *,
    sampling_rate: int = 16000,
    threshold: float = _DEFAULT_VAD_THRESHOLD,
    min_speech_ms: int = _DEFAULT_MIN_SPEECH_MS,
    min_silence_ms: int = _DEFAULT_MIN_SILENCE_MS,
    speech_pad_ms: int = _DEFAULT_SPEECH_PAD_MS,
    window_size: int = _DEFAULT_VAD_WINDOW,
    max_speech_s: float = 20.0,
) -> list[dict[str, float]]:
    """Compute speech clips in seconds matching Faster-Whisper-XXL silero_v4_fw thresholds."""
    import numpy as np

    total_samples = len(audio)
    if total_samples == 0:
        return []
    h = np.zeros((2, 1, 64), dtype=np.float32)
    c = np.zeros((2, 1, 64), dtype=np.float32)
    sr_arr = np.array(sampling_rate, dtype=np.int64)
    probs: list[float] = []
    for start in range(0, total_samples, window_size):
        chunk = audio[start : start + window_size]
        if len(chunk) < window_size:
            chunk = np.pad(chunk, (0, window_size - len(chunk)))
        out, h, c = session.run(None, {"input": chunk[None, :], "sr": sr_arr, "h": h, "c": c})
        probs.append(float(out[0, 0]))

    neg_threshold = max(threshold - 0.15, 0.01)
    min_speech_samples = sampling_rate * min_speech_ms / 1000.0
    speech_pad_samples = sampling_rate * speech_pad_ms / 1000.0
    effective_max_s = max(1.0, min(float(max_speech_s), 29.0))
    max_speech_samples = max(
        float(window_size),
        sampling_rate * effective_max_s - window_size - 2 * speech_pad_samples,
    )
    min_silence_samples = sampling_rate * min_silence_ms / 1000.0
    min_silence_at_max = sampling_rate * 98.0 / 1000.0

    triggered = False
    speeches: list[dict[str, int]] = []
    current: dict[str, int] = {}
    temp_end = prev_end = next_start = 0

    for idx, prob in enumerate(probs):
        pos = window_size * idx
        if prob >= threshold and temp_end:
            temp_end = 0
            if next_start < prev_end:
                next_start = pos
        if prob >= threshold and not triggered:
            triggered = True
            current["start"] = pos
            continue
        if triggered and pos - current["start"] > max_speech_samples:
            if prev_end:
                current["end"] = prev_end
                speeches.append(current)
                current = {}
                if next_start < prev_end:
                    triggered = False
                else:
                    current["start"] = next_start
                prev_end = next_start = temp_end = 0
            else:
                current["end"] = pos
                speeches.append(current)
                current = {}
                prev_end = next_start = temp_end = 0
                triggered = False
                continue
        if prob < neg_threshold and triggered:
            if not temp_end:
                temp_end = pos
            if pos - temp_end > min_silence_at_max:
                prev_end = temp_end
            if pos - temp_end < min_silence_samples:
                continue
            current["end"] = temp_end
            if current["end"] - current["start"] > min_speech_samples:
                speeches.append(current)
            current = {}
            prev_end = next_start = temp_end = 0
            triggered = False

    if current and (total_samples - current["start"]) > min_speech_samples:
        current["end"] = total_samples
        speeches.append(current)

    for idx, speech in enumerate(speeches):
        if idx == 0:
            speech["start"] = int(max(0, speech["start"] - speech_pad_samples))
        if idx != len(speeches) - 1:
            gap = speeches[idx + 1]["start"] - speech["end"]
            if gap < 2 * speech_pad_samples:
                speech["end"] += int(gap // 2)
                speeches[idx + 1]["start"] = int(max(0, speeches[idx + 1]["start"] - gap // 2))
            else:
                speech["end"] = int(min(total_samples, speech["end"] + speech_pad_samples))
                speeches[idx + 1]["start"] = int(max(0, speeches[idx + 1]["start"] - speech_pad_samples))
        else:
            speech["end"] = int(min(total_samples, speech["end"] + speech_pad_samples))

    # Cap every clip strictly under 30s so BatchedInferencePipeline never truncates a window.
    clips: list[dict[str, float]] = []
    for speech in speeches:
        start_s = speech["start"] / sampling_rate
        end_s = speech["end"] / sampling_rate
        while end_s - start_s > 29.5:
            mid = start_s + effective_max_s
            clips.append({"start": start_s, "end": mid})
            start_s = mid
        if end_s > start_s:
            clips.append({"start": start_s, "end": end_s})
    return clips


def _format_srt_timestamp(milliseconds: int) -> str:
    ms = max(0, int(milliseconds))
    seconds, rem_ms = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{rem_ms:03d}"


def segments_to_srt_xxl_style(
    segments: Sequence[Any],
    *,
    max_gap: float = 3.0,
    max_line_width: int = 1000,
) -> str:
    """Split word-timestamped segments into sentence cues matching XXL --sentence."""
    captions: list[tuple[float, float, str]] = []
    for seg in segments:
        words = getattr(seg, "words", None)
        if words:
            pending = []
            for word in words:
                if pending and (word.start - pending[-1].end) >= max_gap:
                    captions.append((pending[0].start, pending[-1].end, "".join(w.word for w in pending)))
                    pending = []
                pending.append(word)
                current_text = "".join(w.word for w in pending).strip()
                if word.word.rstrip().endswith(_SENTENCE_ENDINGS) or len(current_text) >= max_line_width:
                    captions.append((pending[0].start, pending[-1].end, "".join(w.word for w in pending)))
                    pending = []
            if pending:
                captions.append((pending[0].start, pending[-1].end, "".join(w.word for w in pending)))
        else:
            captions.append((seg.start, seg.end, seg.text))

    blocks: list[str] = []
    prev_start_ms = 0
    for start, end, text in captions:
        clean = text.strip()
        if not clean:
            continue
        start_ms = max(0, round(float(start) * 1000))
        end_ms = max(0, round(float(end) * 1000))
        if start_ms < prev_start_ms:
            start_ms = prev_start_ms
        if end_ms <= start_ms:
            end_ms = start_ms + 50
        prev_start_ms = start_ms
        blocks.append(
            f"{len(blocks) + 1}\n"
            f"{_format_srt_timestamp(start_ms)} --> {_format_srt_timestamp(end_ms)}\n"
            f"{clean}\n"
        )
    return "\n".join(blocks)


@dataclass(frozen=True)
class _PreparedAudio:
    audio_path: Path
    waveform: Any
    duration_s: float
    clips: list[dict[str, float]] | None


def _default_decode_audio(audio_path: Path):
    from faster_whisper.audio import decode_audio

    return decode_audio(str(audio_path), sampling_rate=16000)


class PersistentNativeTranscriber:
    """In-process CTranslate2 Whisper engine that loads large-v3 once and prefetches CPU decode+VAD."""

    def __init__(
        self,
        *,
        project_root: Path | str,
        prefetch_paths: Sequence[Path] = (),
        cancel_token=None,
        device: str = "cuda",
        beam_size: int = 5,
        patience: float = 2.0,
        whisper_model_cls: Callable[..., Any] | None = None,
        batched_pipeline_cls: Callable[..., Any] | None = None,
        audio_decoder: Callable[[Path], Any] | None = None,
        vad_clipper: Callable[[Any, float], list[dict[str, float]]] | None = None,
        gpu_gate=None,
    ) -> None:
        self._project_root = Path(project_root).resolve()
        self._cancel_token = cancel_token
        self._device = device
        self._beam_size = beam_size
        self._patience = patience
        self._whisper_model_cls = whisper_model_cls
        self._batched_pipeline_cls = batched_pipeline_cls
        self._audio_decoder = audio_decoder or _default_decode_audio
        self._vad_clipper = vad_clipper
        self._gpu_gate = gpu_gate

        self._lock = threading.Lock()
        self._vad_lock = threading.Lock()
        self._model = None
        self._pipeline = None
        self._model_key: tuple[str, str, str] | None = None
        self._vad_session = None
        self._vad_checked = False
        self._closed = False

        self._ordered_paths = [Path(p).resolve() for p in prefetch_paths]
        self._path_index = {path: idx for idx, path in enumerate(self._ordered_paths)}
        self._prefetch_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="asmr-asr-prefetch")
            if self._ordered_paths
            else None
        )
        self._prefetched: tuple[Path, Future[_PreparedAudio]] | None = None

    def _checkpoint(self) -> None:
        if self._cancel_token is not None:
            self._cancel_token.checkpoint()

    def _ensure_vad_session(self):
        if self._vad_checked:
            return self._vad_session
        with self._vad_lock:
            if not self._vad_checked:
                onnx_path = find_silero_v4_onnx(self._project_root)
                if onnx_path is not None:
                    self._vad_session = _create_silero_v4_session(onnx_path)
                self._vad_checked = True
        return self._vad_session

    def _prepare_audio(self, audio_path: Path, chunk_length: float) -> _PreparedAudio:
        self._checkpoint()
        waveform = self._audio_decoder(audio_path)
        duration_s = len(waveform) / 16000.0 if hasattr(waveform, "__len__") else 0.0
        self._checkpoint()
        clips: list[dict[str, float]] | None = None
        if self._vad_clipper is not None:
            clips = self._vad_clipper(waveform, chunk_length)
        else:
            session = self._ensure_vad_session()
            if session is not None and duration_s > 0:
                with self._vad_lock:
                    clips = silero_v4_speech_clips(waveform, session, max_speech_s=chunk_length)
        return _PreparedAudio(audio_path=audio_path, waveform=waveform, duration_s=duration_s, clips=clips)

    def _schedule_prefetch(self, audio_path: Path, chunk_length: float) -> None:
        if self._prefetch_pool is None or self._closed:
            return
        if self._cancel_token is not None and self._cancel_token.cancelled:
            return
        future = self._prefetch_pool.submit(self._prepare_audio, audio_path, chunk_length)
        self._prefetched = (audio_path, future)

    def _take_prepared(self, audio_path: Path, chunk_length: float) -> _PreparedAudio:
        prepared: _PreparedAudio | None = None
        if self._prefetched is not None:
            cached_path, future = self._prefetched
            self._prefetched = None
            if cached_path == audio_path:
                prepared = future.result()
            else:
                future.cancel()
        next_idx = self._path_index.get(audio_path)
        if next_idx is not None and next_idx + 1 < len(self._ordered_paths):
            self._schedule_prefetch(self._ordered_paths[next_idx + 1], chunk_length)
        if prepared is None:
            prepared = self._prepare_audio(audio_path, chunk_length)
        return prepared

    def _ensure_model(self, config: FasterWhisperConfig, project_root: Path):
        model_dir = resolve_local_ct2_model_dir(project_root, config.model)
        if model_dir is None:
            raise FileNotFoundError(
                f"Local CTranslate2 Whisper model directory not found for '{config.model}' under {project_root}"
            )
        key = (str(model_dir), self._device, config.compute_type)
        if self._model is not None and self._model_key == key:
            return self._model, self._pipeline
        model_cls = self._whisper_model_cls
        pipeline_cls = self._batched_pipeline_cls
        if model_cls is None or pipeline_cls is None:
            from faster_whisper import BatchedInferencePipeline, WhisperModel

            model_cls = model_cls or WhisperModel
            pipeline_cls = pipeline_cls or BatchedInferencePipeline
        self._model = model_cls(
            str(model_dir),
            device=self._device,
            compute_type=config.compute_type,
            local_files_only=True,
        )
        self._pipeline = pipeline_cls(self._model)
        self._model_key = key
        return self._model, self._pipeline

    def __call__(
        self,
        *,
        audio_path: Path | str,
        transcribe_srt_path: Path | str,
        project_root: Path | str,
        config: FasterWhisperConfig,
        transcription_progress_callback: Callable[[float, float, float], None] | None = None,
    ) -> Path:
        audio = Path(audio_path).resolve()
        target_srt = Path(transcribe_srt_path).resolve()
        root = Path(project_root).resolve()
        chunk_length = float(config.chunk_length or 20)

        with self._lock:
            self._checkpoint()
            # Start decoding the first track in parallel while the GPU model loads.
            if self._model is None and self._prefetched is None and self._prefetch_pool is not None:
                self._schedule_prefetch(audio, chunk_length)
            model, pipeline = self._ensure_model(config, root)
            prepared = self._take_prepared(audio, chunk_length)
            self._checkpoint()

            if config.batched:
                clips = prepared.clips
                if clips is not None and len(clips) == 0 and prepared.duration_s > 0:
                    # Cover the full waveform in bounded windows so quiet/whispered tracks are not truncated.
                    step = max(1.0, min(chunk_length, 29.0))
                    clips = []
                    cursor = 0.0
                    while cursor < prepared.duration_s:
                        end = min(prepared.duration_s, cursor + step)
                        clips.append({"start": cursor, "end": end})
                        cursor = end
                kwargs: dict[str, Any] = {
                    "language": config.language,
                    "batch_size": config.batch_size,
                    "beam_size": self._beam_size,
                    "patience": self._patience,
                    "chunk_length": int(chunk_length),
                    "word_timestamps": config.word_timestamps,
                    "without_timestamps": True,
                }
                if config.initial_prompt is not None:
                    kwargs["initial_prompt"] = config.initial_prompt
                if clips is not None:
                    kwargs["vad_filter"] = False
                    kwargs["clip_timestamps"] = clips
                else:
                    kwargs["vad_filter"] = config.vad_filter
            else:
                kwargs = {
                    "language": config.language,
                    "beam_size": self._beam_size,
                    "patience": self._patience,
                    "word_timestamps": config.word_timestamps,
                    "vad_filter": config.vad_filter,
                }
                if config.initial_prompt is not None:
                    kwargs["initial_prompt"] = config.initial_prompt

            gpu_ctx = (
                self._gpu_gate.exclusive(self._cancel_token)
                if self._gpu_gate is not None
                else nullcontext()
            )
            with gpu_ctx:
                collected = []
                last_report = 0.0
                last_reported_s = -1.0
                total_s = prepared.duration_s

                def _emit_progress(current_s: float, *, force: bool = False) -> None:
                    nonlocal last_report, last_reported_s
                    if transcription_progress_callback is None or total_s <= 0:
                        return
                    clamped_s = min(max(0.0, current_s), total_s)
                    if clamped_s < last_reported_s:
                        clamped_s = last_reported_s
                    now = time.monotonic()
                    if force:
                        if clamped_s <= last_reported_s:
                            return
                    elif now - last_report < _PROGRESS_MIN_INTERVAL_S:
                        return
                    last_report = now
                    last_reported_s = clamped_s
                    transcription_progress_callback(min(clamped_s / total_s, 1.0), clamped_s, total_s)

                batch_size = max(1, int(config.batch_size))
                if config.batched and clips and len(clips) > batch_size:
                    # Run clips in exact GPU batch slices so progress callbacks and
                    # cancellation checkpoints fire immediately after each GPU batch.
                    for start_idx in range(0, len(clips), batch_size):
                        self._checkpoint()
                        batch_clips = clips[start_idx : start_idx + batch_size]
                        batch_kwargs = {**kwargs, "clip_timestamps": batch_clips}
                        segments_iter, info = pipeline.transcribe(prepared.waveform, **batch_kwargs)
                        if kwargs.get("language") is None:
                            detected = getattr(info, "language", None)
                            if detected:
                                kwargs["language"] = detected
                        batch_max_s = 0.0
                        for seg in segments_iter:
                            self._checkpoint()
                            collected.append(seg)
                            seg_end = float(getattr(seg, "end", 0.0))
                            if seg_end > batch_max_s:
                                batch_max_s = seg_end
                        batch_end_s = max(batch_max_s, float(batch_clips[-1]["end"]))
                        _emit_progress(batch_end_s, force=True)
                else:
                    if config.batched:
                        segments_iter, _info = pipeline.transcribe(prepared.waveform, **kwargs)
                    else:
                        segments_iter, _info = model.transcribe(prepared.waveform, **kwargs)
                    max_seg_s = 0.0
                    for seg in segments_iter:
                        self._checkpoint()
                        collected.append(seg)
                        seg_end = float(getattr(seg, "end", 0.0))
                        if seg_end > max_seg_s:
                            max_seg_s = seg_end
                        _emit_progress(seg_end)
                    if max_seg_s > last_reported_s:
                        _emit_progress(max_seg_s, force=True)

                if (transcription_progress_callback is not None and total_s > 0
                        and collected and last_reported_s < total_s):
                    transcription_progress_callback(1.0, total_s, total_s)

            self._checkpoint()
            srt_text = segments_to_srt_xxl_style(collected)
            target_srt.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = target_srt.with_name(f"{target_srt.name}.{uuid4().hex}.tmp")
            try:
                with tmp_path.open("wb") as handle:
                    handle.write(srt_text.encode("utf-8"))
                    handle.flush()
                os.replace(tmp_path, target_srt)
            finally:
                tmp_path.unlink(missing_ok=True)
            return target_srt

    def rescue_stereo(self, audio, raw, checkpoint):
        """Reuse the active model and the same GPU exclusivity as primary ASR."""
        from .stereo_rescue import rescue_stereo

        with self._lock:
            checkpoint()
            gate = self._gpu_gate.exclusive(self._cancel_token) if self._gpu_gate is not None else nullcontext()
            with gate:
                return rescue_stereo(raw, audio, self._model, checkpoint)

    def close(self) -> None:
        self._closed = True
        if self._prefetched is not None:
            self._prefetched[1].cancel()
            self._prefetched = None
        if self._prefetch_pool is not None:
            self._prefetch_pool.shutdown(wait=False, cancel_futures=True)
            self._prefetch_pool = None
        self._pipeline = None
        self._model = None
        self._vad_session = None
