"""Phase 1A opt-in safe-plan entry point; scheduling remains in pipeline.run_tasks."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
import inspect
import subprocess
import hashlib
import os
from pathlib import Path
import shutil
import threading
import time

from .gui_plan import (ExecutionPlan, PlannedTrack, Provenance, file_stamp, is_existing_subtitle_skip,
                       make_provenance, path_key, validate_srt)
from .local_faster_whisper import FasterWhisperConfig, find_faster_whisper_model_dir, run_faster_whisper_transcription
from .native_faster_whisper import PersistentNativeTranscriber
from .pipeline import TaskResult, process_audio_task, run_tasks
from .runtime import CancellationToken, ObserverError, PipelineCancelled, PipelineEvent, TaskRuntime
from .gui_errors import ExecutionFailure, failure_record, srt_failure
from .srt_normalization import normalize_srt_bytes, TimestampOrderError, WARNING_CODE, FALLBACK_WARNING_CODE
from .work_prompt import build_work_initial_prompt, extract_work_vocabulary
from .srt_utils import parse_srt_file
from .stereo_rescue import WARNING as RESCUE_WARNING, has_stereo_target


_BYTES_PER_SECOND_BY_EXT = {
    ".wav": 176400.0,
    ".flac": 100000.0,
    ".mp3": 24000.0,
    ".m4a": 24000.0,
    ".ogg": 24000.0,
    ".opus": 16000.0,
    ".aac": 24000.0,
}


def _estimated_duration_seconds(track: PlannedTrack) -> float:
    size_bytes = track.source_stamp[3] if len(track.source_stamp) >= 4 and isinstance(track.source_stamp[3], (int, float)) else 0
    bps = _BYTES_PER_SECOND_BY_EXT.get(track.task.audio_path.suffix.lower(), 100000.0)
    return float(size_bytes) / bps


def ordered_execution_tracks(plan: ExecutionPlan) -> list[PlannedTrack]:
    """Order ready tracks per Work (1 shortest warmup -> LPT descending) without crossing Work boundaries.

    Preserves Work-scoped intermediate cleanup and frozen plan identity while minimizing
    both Sakura cold-start bubbles and long-track translation tails.
    """
    planned = list(plan.planned_tracks)
    by_work: dict[str, list[PlannedTrack]] = {}
    for track in planned:
        by_work.setdefault(track.work_id, []).append(track)

    ordered: list[PlannedTrack] = []
    seen_works: set[str] = set()
    work_ids = [w.work_id for w in plan.works if w.work_id in by_work]
    for work_id in by_work:
        if work_id not in work_ids:
            work_ids.append(work_id)

    for work_id in work_ids:
        if work_id in seen_works:
            continue
        seen_works.add(work_id)
        group = by_work[work_id]
        independent_process = [t for t in group if t.task.action == "process" and not t.dependencies]
        others = [t for t in group if not (t.task.action == "process" and not t.dependencies)]
        if len(independent_process) >= 3:
            shortest = min(independent_process, key=lambda t: (_estimated_duration_seconds(t), t.ordinal))
            rest = sorted(
                (t for t in independent_process if t.track_id != shortest.track_id),
                key=lambda t: (-_estimated_duration_seconds(t), t.ordinal),
            )
            ordered.extend([shortest, *rest])
        else:
            ordered.extend(independent_process)
        ordered.extend(others)
    return ordered


class _OrderedAsrGate:
    """Strict FIFO/order-preserving ASR permit gate so CPU prefetch hits 100% deterministically."""

    def __init__(self, ordered_track_ids: list[str], permits: int) -> None:
        self._remaining = list(ordered_track_ids)
        self._permits = max(1, int(permits))
        self._active = 0
        self._cond = threading.Condition()

    def acquire(self, track_id: str, cancel_token: CancellationToken) -> None:
        with self._cond:
            while True:
                try:
                    cancel_token.checkpoint()
                except BaseException:
                    if track_id in self._remaining:
                        self._remaining.remove(track_id)
                        self._cond.notify_all()
                    raise
                free = self._permits - self._active
                if free > 0:
                    if track_id not in self._remaining:
                        self._active += 1
                        return
                    if self._remaining[0] == track_id:
                        self._remaining.pop(0)
                        self._active += 1
                        self._cond.notify_all()
                        return
                self._cond.wait(timeout=0.05)

    def release(self) -> None:
        with self._cond:
            self._active -= 1
            self._cond.notify_all()

    def bypass(self, track_id: str) -> None:
        with self._cond:
            if track_id in self._remaining:
                self._remaining.remove(track_id)
                self._cond.notify_all()


@dataclass(frozen=True)
class TrackOutcome(TaskResult):
    track_id: str = ""
    warnings: tuple[str, ...] = ()
    provenance: tuple[Provenance, ...] = ()
    failure: dict | None = None


def _publish_new(source: Path, target: Path) -> None:
    """Same-volume atomic publication without replacing an existing target.

    Exclusive temp creation also refuses stale/foreign temps. Cross-instance
    ownership is still a separate Phase 1B gate, not claimed by this helper.
    """
    validate_srt(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    created = False
    try:
        with tmp.open("xb") as output:
            created = True
            with source.open("rb") as input_file:
                shutil.copyfileobj(input_file, output)
        os.link(tmp, target)  # Unlike replace(), fails if a final appeared late.
    finally:
        if created:
            tmp.unlink(missing_ok=True)


def _config(plan: ExecutionPlan, project_root: Path):
    s = plan.settings
    if s["transcribe_backend"] == "kotoba":
        from .kotoba_faster_whisper import KotobaFasterWhisperConfig
        return KotobaFasterWhisperConfig(
            model=s["transcribe_model"], language=s["src_lang"],
            device=s["kotoba_device"], compute_type=s["transcribe_compute_type"],
            chunk_length=s["kotoba_chunk_length"], condition_on_previous_text=False,
        )
    return FasterWhisperConfig(
        model=s["transcribe_model"],
        language=s["src_lang"], compute_type=s["transcribe_compute_type"],
        model_dir=find_faster_whisper_model_dir(project_root),
        batched=s["fast_transcribe"], batch_size=s["transcribe_batch_size"],
        sentence=s["fast_transcribe"], chunk_length=s["xxl_chunk_length"],
        initial_prompt=s["initial_prompt"], reprompt=s["initial_prompt"] is not None,
    )


def run_plan(plan: ExecutionPlan, *, project_root: Path | str,
             translator: Callable | None, transcriber: Callable = run_faster_whisper_transcription,
             opencc_converter: Callable, parallel: int | None = None,
             observer: Callable[[PipelineEvent], None] | None = None,
             cancel_token: CancellationToken | None = None,
             normalization_store: Callable | None = None,
             rescue_store: Callable | None = None,
             intermediate_store: Callable | None = None) -> list[TrackOutcome]:
    """Execute a checked plan through the existing scheduler (no new scheduler).

    Ordinary failures are isolated only here. Legacy run_tasks callers retain
    their raise/CLI-exit semantics unless they explicitly supply a processor.
    """
    plan.assert_ready()
    settings = plan.settings
    if parallel is not None and parallel != settings["parallel"]:
        raise ValueError("execution parallel differs from frozen plan settings")
    if (plan.mode == "full") != (translator is not None):
        raise ValueError("translator does not match frozen plan mode")
    if settings["transcribe_backend"] != "xxl" and transcriber is run_faster_whisper_transcription:
        raise ValueError("selected backend requires an explicit compatible transcriber")
    token = cancel_token or CancellationToken()
    lock = threading.RLock()
    outcomes: dict[str, TrackOutcome] = {}
    planned = {track.task.audio_path: track for track in plan.planned_tracks}
    ordered_tracks = ordered_execution_tracks(plan)
    # PersistentNativeTranscriber serializes GPU ASR internally behind a non-FIFO lock;
    # keep gate permits at 1 for it so dispatch strictly matches prefetch_paths even if transcribe_parallel >= 2.
    asr_permits = 1 if isinstance(transcriber, PersistentNativeTranscriber) else settings["transcribe_parallel"]
    asr_gate = _OrderedAsrGate(
        [t.track_id for t in ordered_tracks if t.task.action == "process" and not t.task.transcribe_srt_path.exists()],
        permits=asr_permits,
    )
    tracks_by_work: dict[str, list[str]] = {}
    for item in plan.tracks:
        tracks_by_work.setdefault(item.work_id, []).append(item.task.audio_path.name)
    work_vocab: dict[str, tuple[str, ...]] = {
        work.work_id: extract_work_vocabulary(work.relative_path, tracks_by_work.get(work.work_id, ()))
        for work in plan.works
    }
    work_prompts: dict[str, str | None] = {}
    if settings.get("initial_prompt") is not None:
        for work in plan.works:
            work_prompts[work.work_id] = build_work_initial_prompt(
                settings["initial_prompt"],
                work.relative_path,
                tracks_by_work.get(work.work_id, ()),
            )

    def emit(event: PipelineEvent) -> None:
        if observer is not None:
            with lock:
                try:
                    observer(event)
                except Exception as exc:
                    token.cancel("run_aborted")
                    raise ObserverError("observer failed") from exc

    def process(*, index, task, progress_callback, project_root, faster_whisper_config,
                transcriber, transcribe_semaphore, translator, opencc_converter):
        track = planned[task.audio_path]
        started = False
        asr_acquired = False
        receipts = []
        timestamp_warnings = []
        quality_warnings = []
        normalized_stamp = None
        stage = None
        expected_inventory = dict(plan.inventory)

        def unchanged(path):
            if file_stamp(path) != expected_inventory[path]:
                raise ExecutionFailure("OUTPUT_CHANGED")

        def stage_changed(name):
            nonlocal stage
            stage = name
            if name == "transcript_correction" and normalized_stamp is not None:
                if file_stamp(task.transcribe_srt_path) != normalized_stamp:
                    raise ValueError("normalized ASR output changed before correction")
            emit(PipelineEvent("stage_changed", track.track_id, name, "running"))
            if name == "waiting_asr":
                for path in [task.transcribe_srt_path, task.translate_srt_path, task.opencc_srt_path]:
                    unchanged(path)

        def finish(status, reason, output=None, warnings=(), failure=None):
            warnings = tuple(dict.fromkeys((*warnings, *timestamp_warnings, *quality_warnings)))
            if failure is None and status in {"not_started", "cancelled"}:
                code = {"dependency_failed": "DEPENDENCY_FAILED", "source_changed": "SOURCE_CHANGED",
                        "run_cancelled": "CANCELLATION_REQUESTED"}.get(reason, "RUN_ABORTED")
                failure = failure_record(code, stage)
            result = TrackOutcome(status, reason, task.audio_path, output, track.track_id,
                                  warnings, tuple(receipts), failure)
            with lock:
                outcomes[track.track_id] = result
            event = {"failed": "track_failed", "cancelled": "track_cancelled",
                     "not_started": "track_not_started"}.get(status, "track_finished")
            emit(PipelineEvent(event, track.track_id, stage, status,
                               reason=reason, failure=failure, warnings=warnings))
            return result

        def check_srt(path):
            try:
                validate_srt(path)
            except Exception as exc:
                raise srt_failure(exc, path) from exc

        def validate(path):
            check_srt(path)
            kind = {path_key(p): role for role, p in [
                ("transcription", task.transcribe_srt_path), ("translation", task.translate_srt_path),
                ("opencc", task.opencc_srt_path)]}.get(path_key(path))
            if kind:
                receipts.append(make_provenance(plan, track.track_id, path, kind))
                if intermediate_store is not None:
                    intermediate_store(track.track_id, path)

        def check_normalized_outputs():
            if normalized_stamp is not None:
                token.checkpoint()
                if file_stamp(task.audio_path) != track.source_stamp:
                    raise ValueError("source changed after normalization")
                for proof in receipts:
                    if hashlib.sha256(Path(proof.output_key).read_bytes()).hexdigest() != proof.output_hash:
                        raise ValueError("validated stage output changed after normalization")

        def gated_transcriber(**kwargs):
            nonlocal normalized_stamp, asr_acquired
            asr_gate.acquire(track.track_id, token)
            asr_acquired = True
            try:
                token.checkpoint()
                stage_changed("asr")
                token.checkpoint()
                if file_stamp(task.audio_path) != track.source_stamp:
                    raise ExecutionFailure("SOURCE_CHANGED")
                if task.transcribe_srt_path.exists():
                    raise ValueError("unexpected transcript appeared before ASR")
                if progress_callback:
                    progress_callback(index, task, "running", None)
                def report(ratio, current, total):
                    emit(PipelineEvent("asr_progress", track.track_id, "asr", "running", (ratio, current, total)))
                parameters = inspect.signature(transcriber).parameters
                if "transcription_progress_callback" in parameters or any(p.kind == p.VAR_KEYWORD for p in parameters.values()):
                    kwargs["transcription_progress_callback"] = report
                try:
                    result = transcriber(**kwargs)
                except (ObserverError, PipelineCancelled, ExecutionFailure):
                    raise
                except Exception as exc:
                    code = "ASR_PROCESS_FAILED" if isinstance(exc, subprocess.CalledProcessError) or exc.args == ("ASR_NATIVE_EXIT_UNSUCCESSFUL",) else "ASR_EXECUTION_FAILED"
                    raise ExecutionFailure(code, exc) from exc
                if not Path(result).is_file():
                    raise ExecutionFailure("ASR_OUTPUT_MISSING")
                if path_key(Path(result)) != path_key(task.transcribe_srt_path):
                    raise ValueError("ASR returned an unowned output path")
                token.checkpoint()
                if file_stamp(task.audio_path) != track.source_stamp:
                    raise ValueError("source changed during ASR")
                replacement = None
                blocks = None
                try:
                    validate_srt(Path(result))
                except ValueError:
                    stamp = file_stamp(Path(result))
                    raw = Path(result).read_bytes()
                    if hashlib.sha256(raw).hexdigest() != stamp[-1]:
                        raise ValueError("ASR output changed while reading")
                    normalized, changes = normalize_srt_bytes(raw)
                    if not changes:
                        raise TimestampOrderError("strict_validation")
                    if normalization_store is None:
                        raise TimestampOrderError("audit_store_required")
                    normalization_store(track.track_id, raw, normalized, changes)
                    replacement = normalized
                else:
                    from .cli import DEFAULT_ASMR_INITIAL_PROMPT
                    blocks = parse_srt_file(Path(result))
                    if (rescue_store is not None and isinstance(transcriber, PersistentNativeTranscriber)
                            and settings["transcribe_backend"] == "native" and settings["fast_transcribe"]
                            and settings["src_lang"] == "ja"
                            and settings["initial_prompt"] == DEFAULT_ASMR_INITIAL_PROMPT
                            and has_stereo_target(blocks, DEFAULT_ASMR_INITIAL_PROMPT)):
                        stamp = file_stamp(Path(result))
                        raw = Path(result).read_bytes()
                        if hashlib.sha256(raw).hexdigest() != stamp[-1]:
                            raise ValueError("ASR output changed before stereo retry")
                        rescue = transcriber.rescue_stereo(task.audio_path, raw, token.checkpoint)
                        if rescue:
                            replacement, evidence = rescue
                            token.checkpoint()
                            rescue_store(track.track_id, raw, replacement, evidence)
                            changes = None
                if replacement is not None:
                    blocks = None
                    temporary = task.transcribe_srt_path.with_name(task.transcribe_srt_path.name + ".tmp")
                    created = False
                    try:
                        with temporary.open("xb") as output:
                            created = True
                            output.write(replacement)
                            output.flush()
                            os.fsync(output.fileno())
                        validate_srt(temporary)
                        token.checkpoint()
                        if (file_stamp(task.audio_path) != track.source_stamp or
                                file_stamp(Path(result)) != stamp):
                            raise ValueError("source or ASR output changed before normalization publication")
                        os.replace(temporary, result)
                        normalized_stamp = file_stamp(Path(result))
                        if normalized_stamp[-1] != hashlib.sha256(replacement).hexdigest():
                            raise ValueError("normalized ASR output changed during publication")
                    finally:
                        if created:
                            temporary.unlink(missing_ok=True)
                    if changes is None:
                        quality_warnings.append(RESCUE_WARNING)
                    else:
                        timestamp_warnings.append(WARNING_CODE)
                        if changes[0].get("fallback"):
                            timestamp_warnings.append(FALLBACK_WARNING_CODE)
                # Repetition is common in ASMR. Flag only sustained dominance for
                # listening review, without modifying text or skipping translation.
                counts = Counter(" ".join(block.text).strip() for block in (blocks or parse_srt_file(Path(result))))
                counts.pop("", None)
                total = sum(counts.values())
                if total >= 20 and max(counts.values()) * 2 >= total:
                    quality_warnings.append("ASR_HIGH_REPETITION")
                emit(PipelineEvent("asr_completed", track.track_id, "asr", "running"))
                return result
            finally:
                asr_gate.release()

        try:
            if token.cancelled:
                return finish("not_started", token.reason)
            for dependency in track.dependencies:
                with lock:
                    source_result = outcomes.get(dependency)
                if source_result is None or source_result.status not in {"success", "transcribed", "copied", "skipped"}:
                    return finish("not_started", "dependency_failed")
            if file_stamp(task.audio_path) != track.source_stamp:
                return finish("not_started", "source_changed")
            if task.action == "skip":
                output = task.existing_subtitle_path if is_existing_subtitle_skip(task) else task.final_srt_path
                unchanged(output)
                stage_changed("skip")
                warning = ("unverified_legacy",) if track.verification == "unverified_legacy" else ()
                return finish("skipped", task.reason if is_existing_subtitle_skip(task) else "existing_srt", output, warning)
            started = True
            emit(PipelineEvent("track_started", track.track_id, status="running"))
            for path in [task.final_srt_path, task.transcribe_srt_path, task.translate_srt_path, task.opencc_srt_path]:
                # A dependency may legitimately have just committed a shared output.
                if not track.dependencies:
                    unchanged(path)
            effective_task = task
            if task.action in {"copy_duplicate_audio_subtitle", "copy_existing_subtitle"}:
                target = task.transcribe_srt_path if plan.mode == "transcribe_only" else task.final_srt_path
                effective_task = replace(task, final_srt_path=target)
                token.checkpoint()
                if track.shared_output_owner:
                    # The dependency has already published the single physical
                    # output. This Track certifies a read, never copies/replaces.
                    if (source_result.output_path is None or
                            path_key(source_result.output_path) != path_key(target)):
                        raise ValueError("shared output owner returned a different output")
                    stage_changed("copy")
                    token.checkpoint()
                    check_srt(target)
                    receipts.append(make_provenance(plan, track.track_id, target,
                                                   "transcription" if plan.mode == "transcribe_only" else "final"))
                    return finish("copied", "shared_representative_output", target)
                if task.existing_subtitle_path and path_key(task.existing_subtitle_path) == path_key(target):
                    stage_changed("copy")
                    token.checkpoint()
                    check_srt(target)
                    return finish("copied", "shared_representative_output", target)
            elif task.transcribe_srt_path.exists():
                emit(PipelineEvent("asr_reused", track.track_id, reason="matching_provenance"))
                if track.rescue_origin:
                    quality_warnings.append(RESCUE_WARNING)
            def checked_translator(source, target):
                token.checkpoint()
                report_lock = threading.Lock()
                last_done = -1
                last_report = 0.0

                def report_translation(done: int, total: int) -> None:
                    nonlocal last_done, last_report
                    if total < 1 or done < 0 or done > total:
                        return
                    now = time.monotonic()
                    with report_lock:
                        if done <= last_done:
                            return
                        if done not in (0, total) and (now - last_report) < 0.15:
                            return
                        last_done = done
                        last_report = now
                        emit(PipelineEvent(
                            "translation_progress", track.track_id, "translation", "running",
                            (done / total, float(done), float(total)),
                        ))

                try:
                    parameters = inspect.signature(translator).parameters
                    call_kwargs = {}
                    if "progress_callback" in parameters or any(p.kind == p.VAR_KEYWORD for p in parameters.values()):
                        call_kwargs["progress_callback"] = report_translation
                    if "work_id" in parameters:
                        call_kwargs["work_id"] = track.work_id
                    if "work_terms" in parameters:
                        call_kwargs["work_terms"] = work_vocab.get(track.work_id, ())
                    output = translator(source, target, **call_kwargs)
                except (ObserverError, PipelineCancelled, ExecutionFailure):
                    raise
                except Exception as exc:
                    raise ExecutionFailure("TRANSLATION_FAILED", exc) from exc
                if path_key(Path(output)) != path_key(target):
                    raise ValueError("translator returned an unowned output path")
                return output

            def checked_opencc(source, target):
                token.checkpoint()
                try:
                    output = opencc_converter(source, target)
                except (ObserverError, PipelineCancelled, ExecutionFailure):
                    raise
                except Exception as exc:
                    raise ExecutionFailure("OPENCC_FAILED", exc) from exc
                if path_key(Path(output)) != path_key(target):
                    raise ValueError("OpenCC returned an unowned output path")
                return output
            def publish(source, target):
                check_normalized_outputs()
                try:
                    _publish_new(source, target)
                except (ObserverError, PipelineCancelled, ExecutionFailure):
                    raise
                except Exception as exc:
                    raise ExecutionFailure("OUTPUT_PUBLICATION_FAILED", exc) from exc
            effective_fw_config = faster_whisper_config
            if isinstance(faster_whisper_config, FasterWhisperConfig) and track.work_id in work_prompts:
                work_prompt = work_prompts[track.work_id]
                if work_prompt != faster_whisper_config.initial_prompt:
                    effective_fw_config = replace(faster_whisper_config, initial_prompt=work_prompt)
            runtime = TaskRuntime(stage_changed, token.checkpoint, validate, publish)
            result = process_audio_task(
                effective_task, project_root=project_root, faster_whisper_config=effective_fw_config,
                transcriber=gated_transcriber, translator=checked_translator if translator is not None else None,
                opencc_converter=checked_opencc, runtime=runtime,
            )
            if result.output_path is not None and result.status in {"success", "copied", "transcribed"}:
                check_normalized_outputs()
                check_srt(result.output_path)
                receipts.append(make_provenance(plan, track.track_id, result.output_path,
                                               "transcription" if plan.mode == "transcribe_only" else "final"))
            if result.status == "skipped" and result.output_path is not None:
                unchanged(result.output_path)
            return finish(result.status, result.reason, result.output_path)
        except ObserverError:
            raise
        except PipelineCancelled:
            return finish("cancelled" if started else "not_started", token.reason)
        except TimestampOrderError as exc:
            error = srt_failure(exc, task.transcribe_srt_path)
            failure = failure_record(error.code, stage,
                                     exception_type=error.exception_type, details=error.details)
            reason = str(exc) if error.code == "SRT_TIMESTAMP_ORDER_INVALID" else error.code
            return finish("failed", reason, failure=failure)
        except Exception as exc:
            code = exc.code if isinstance(exc, ExecutionFailure) else (
                "SRT_VALIDATION_FAILED" if isinstance(exc, ValueError) and stage in {"translation", "opencc", "traditional_correction"} else
                "TRANSCRIPT_CORRECTION_FAILED" if stage == "transcript_correction" else "INTERNAL_EXECUTION_ERROR")
            failure = failure_record(code, stage, exception_type=getattr(exc, "exception_type", type(exc).__name__),
                                     details=getattr(exc, "details", None))
            return finish("failed", code, failure=failure)
        finally:
            if not asr_acquired:
                asr_gate.bypass(track.track_id)

    for track in plan.planned_tracks:
        emit(PipelineEvent("track_queued", track.track_id, status="queued"))
    planned_ids = {t.track_id for t in plan.planned_tracks}
    if any(dep not in planned_ids for t in plan.planned_tracks for dep in t.dependencies):
        raise ValueError("dependency is outside planned execution")
    index_by_id = {t.track_id: idx for idx, t in enumerate(plan.planned_tracks)}
    ready_order = [index_by_id[t.track_id] for t in ordered_tracks]
    results = run_tasks(
        [t.task for t in plan.planned_tracks], project_root=project_root,
        faster_whisper_config=_config(plan, Path(project_root)), translator=translator,
        transcriber=transcriber, opencc_converter=opencc_converter,
        parallel=settings["parallel"], transcribe_parallel=settings["transcribe_parallel"],
        task_processor=process,
        task_dependencies={t.task.audio_path: tuple(plan.track_index[dep].task.audio_path for dep in t.dependencies)
                           for t in plan.planned_tracks},
        ready_order=ready_order,
    )
    by_audio = {r.audio_path: r for r in results}
    return [by_audio[t.task.audio_path] for t in plan.planned_tracks]
