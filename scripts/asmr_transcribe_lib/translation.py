from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from pathlib import Path
import threading

import httpx

from .openai_compatible import (
    DEFAULT_FREQUENCY_PENALTY,
    DEFAULT_HISTORY_MAX_LINES,
    OpenAICompatibleError,
    SAKURA_QWEN3_MODEL,
    chat_completion_json_array,
    is_sakura_model,
    resolve_sakura_glossary,
)
from .srt_utils import parse_srt_file, replace_block_text, validate_same_timing, write_srt_file
from .work_prompt import extract_srt_glossary_terms

DEFAULT_RETRY_STEP = 0.15


class GpuPhaseGate:
    """Writer-priority RW lock: GPU ASR runs exclusively while translation requests share GPU."""

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._active_readers = 0
        self._writer_active = False
        self._writers_waiting = 0

    def is_writer_pending_or_active(self) -> bool:
        with self._cond:
            return self._writer_active or self._writers_waiting > 0

    @contextmanager
    def exclusive(self, cancel_token=None):
        with self._cond:
            self._writers_waiting += 1
            acquired = False
            try:
                while self._writer_active or self._active_readers > 0:
                    if cancel_token is not None:
                        cancel_token.checkpoint()
                    self._cond.wait(timeout=0.05)
                if cancel_token is not None:
                    cancel_token.checkpoint()
                self._writer_active = True
                acquired = True
            finally:
                self._writers_waiting -= 1
                if not acquired:
                    self._cond.notify_all()
        try:
            yield
        finally:
            with self._cond:
                self._writer_active = False
                self._cond.notify_all()

    @contextmanager
    def shared(self):
        with self._cond:
            while self._writer_active or self._writers_waiting > 0:
                self._cond.wait()
            self._active_readers += 1
        try:
            yield
        finally:
            with self._cond:
                self._active_readers -= 1
                if self._active_readers == 0:
                    self._cond.notify_all()


class SharedTranslationPool:
    """Shared keep-alive HTTP client and slot-aligned concurrency gate across files and chunks."""

    def __init__(
        self,
        *,
        max_slots: int = 6,
        timeout: float = 120.0,
        client: httpx.Client | None = None,
        gpu_gate: GpuPhaseGate | None = None,
    ) -> None:
        self.max_slots = max(1, int(max_slots))
        self.semaphore = threading.Semaphore(self.max_slots)
        self.gpu_gate = gpu_gate
        self._owns_client = client is None
        limits = httpx.Limits(
            max_connections=self.max_slots + 2,
            max_keepalive_connections=self.max_slots + 2,
        )
        self.client = client or httpx.Client(timeout=timeout, limits=limits)
        self._lock = threading.Lock()
        self._active_files = 0
        self._active_workers = 0
        self._work_glossary_locks: dict[str, threading.Lock] = {}
        self._work_glossaries: dict[str, dict[str, str]] = {}
        self._work_attempted_terms: dict[str, set[str]] = {}
        self.executor = ThreadPoolExecutor(max_workers=self.max_slots, thread_name_prefix="asmr-qwen3")

    def resolve_work_glossary(
        self,
        work_id: str,
        terms: Sequence[str],
        *,
        base_url: str,
        model: str,
        client: httpx.Client | None = None,
    ) -> dict[str, str]:
        """Resolve and cache per-Work proper-noun translations once under a per-Work lock."""
        clean_terms = [t for t in dict.fromkeys(terms) if t]
        if not clean_terms:
            return {}
        with self._lock:
            work_lock = self._work_glossary_locks.setdefault(work_id, threading.Lock())
        with work_lock:
            glossary = self._work_glossaries.setdefault(work_id, {})
            attempted = self._work_attempted_terms.setdefault(work_id, set())
            remaining_budget = max(0, 12 - len(attempted))
            missing = [term for term in clean_terms if term not in attempted][:remaining_budget]
            if missing:
                attempted.update(missing)
                gate_ctx = self.gpu_gate.shared() if self.gpu_gate is not None else nullcontext()
                try:
                    # Acquire semaphore outside gpu_gate to match chunk translation lock order.
                    with self.semaphore:
                        with gate_ctx:
                            resolved = resolve_sakura_glossary(
                                base_url=base_url,
                                model=model,
                                terms=missing,
                                client=client or self.client,
                            )
                    glossary.update(resolved)
                except OpenAICompatibleError:
                    pass
            return dict(glossary)

    def get_work_glossary(self, work_id: str) -> dict[str, str]:
        """Return already-cached glossary entries for a Work without issuing any HTTP request."""
        with self._lock:
            work_lock = self._work_glossary_locks.get(work_id)
        if work_lock is None:
            return {}
        with work_lock:
            return dict(self._work_glossaries.get(work_id, {}))

    @contextmanager
    def enter_file(self):
        with self._lock:
            self._active_files += 1
            active = self._active_files
        try:
            yield max(1, self.max_slots // active)
        finally:
            with self._lock:
                self._active_files -= 1

    def acquire_primary_worker(self) -> None:
        with self._lock:
            self._active_workers += 1

    def claim_extra_workers(self, remaining_chunks: int) -> int:
        if remaining_chunks < 2:
            return 0
        if self.gpu_gate is not None and self.gpu_gate.is_writer_pending_or_active():
            return 0
        with self._lock:
            free = self.max_slots - self._active_workers
            if free <= 0:
                return 0
            active_files = max(1, self._active_files)
            share = (free + active_files - 1) // active_files
            extra = min(remaining_chunks - 1, free, share)
            self._active_workers += extra
            return extra

    def release_worker(self) -> None:
        with self._lock:
            self._active_workers -= 1

    def close(self) -> None:
        self.executor.shutdown(wait=True)
        if self._owns_client:
            self.client.close()


def translate_srt_to_simplified(
    source_srt_path: Path | str,
    target_srt_path: Path | str,
    *,
    base_url: str,
    model: str,
    client: httpx.Client | None = None,
    max_blocks: int = 50,
    max_retries: int = 2,
    context_lines: int = DEFAULT_HISTORY_MAX_LINES,
    translation_pool: SharedTranslationPool | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    work_id: str | None = None,
    work_terms: Sequence[str] | None = None,
) -> Path:
    source = Path(source_srt_path)
    target = Path(target_srt_path)
    blocks = parse_srt_file(source)
    source_texts = ["\n".join(block.text) for block in blocks]
    # Translate each distinct line once: long runs of repeated SFX lines (かきー。×N)
    # make Sakura lose count of lines, and repeats cost extra requests.
    # Blank blocks are kept as-is: an empty prompt line is dropped by the model and
    # would make every retry fail the line-count check.
    translations: dict[str, str] = {text: text for text in source_texts if not text.strip()}
    unique_texts = [text for text in dict.fromkeys(source_texts) if text not in translations]
    chunks = _chunks(unique_texts, max_blocks)

    owns_client = client is None and translation_pool is None
    active_client = client or (translation_pool.client if translation_pool is not None else httpx.Client(timeout=120.0))
    semaphore = translation_pool.semaphore if translation_pool is not None else None
    gpu_gate = translation_pool.gpu_gate if translation_pool is not None else None
    active_glossary: dict[str, str] | None = None

    all_pairs: list[tuple[list[str], list[str]]] = []
    local_lock = threading.Lock()
    abort_event = threading.Event()
    futures: list[Future[None]] = []
    executor: ThreadPoolExecutor | None = None
    total_chunks = len(chunks)

    def _submit_helper(part: list[list[str]]) -> None:
        nonlocal executor
        with local_lock:
            if executor is None:
                assert translation_pool is not None
                executor = ThreadPoolExecutor(
                    max_workers=translation_pool.max_slots,
                    thread_name_prefix="asmr-translate",
                )
            futures.append(executor.submit(run_range, part))

    def run_range(range_chunks: list[list[str]]) -> None:
        try:
            history: tuple[list[str], list[str]] | None = None
            remaining = list(range_chunks)
            while remaining:
                if abort_event.is_set():
                    return
                if translation_pool is not None and len(remaining) >= 2:
                    extra = translation_pool.claim_extra_workers(len(remaining))
                    if extra > 0:
                        parts = _partition_contiguous(remaining, extra + 1)
                        remaining = parts[0]
                        submitted = 0
                        try:
                            for part in parts[1:]:
                                _submit_helper(part)
                                submitted += 1
                        except Exception:
                            for _ in range(extra - submitted):
                                translation_pool.release_worker()
                            raise
                chunk = remaining.pop(0)
                translated = _translate_chunk_resilient(
                    chunk,
                    base_url=base_url,
                    model=model,
                    client=active_client,
                    max_retries=max_retries,
                    history=history if context_lines > 0 else None,
                    context_lines=context_lines,
                    semaphore=semaphore,
                    gpu_gate=gpu_gate,
                    glossary=active_glossary,
                )
                with local_lock:
                    all_pairs.append((chunk, translated))
                    done_now = len(all_pairs)
                if progress_callback is not None:
                    progress_callback(done_now, total_chunks)
                if context_lines > 0 and chunk:
                    history = (chunk[-context_lines:], translated[-context_lines:])
        except Exception:
            abort_event.set()
            raise
        finally:
            if translation_pool is not None:
                translation_pool.release_worker()

    try:
        if unique_texts and is_sakura_model(model) and (work_id is not None or work_terms is not None):
            candidate_terms = extract_srt_glossary_terms(unique_texts, existing_terms=work_terms or ())
            joined_unique = "\n".join(unique_texts)
            if candidate_terms and any(term in joined_unique for term in candidate_terms):
                if translation_pool is not None and work_id is not None:
                    active_glossary = translation_pool.resolve_work_glossary(
                        work_id,
                        candidate_terms,
                        base_url=base_url,
                        model=model,
                        client=active_client,
                    )
                else:
                    sem_ctx = semaphore if semaphore is not None else nullcontext()
                    gate_ctx = gpu_gate.shared() if gpu_gate is not None else nullcontext()
                    try:
                        with sem_ctx:
                            with gate_ctx:
                                active_glossary = resolve_sakura_glossary(
                                    base_url=base_url,
                                    model=model,
                                    terms=candidate_terms,
                                    client=active_client,
                                )
                    except OpenAICompatibleError:
                        active_glossary = None
            elif translation_pool is not None and work_id is not None:
                active_glossary = translation_pool.get_work_glossary(work_id)
            if not active_glossary:
                active_glossary = None
        if chunks and progress_callback is not None:
            progress_callback(0, total_chunks)
        if chunks and translation_pool is not None and model == SAKURA_QWEN3_MODEL:
            # Qwen3 prompts omit history. Start long chunks first, with at most
            # one window per file so later tracks can also use the shared pool.
            queue = iter(sorted(chunks, key=lambda chunk: -sum(map(len, chunk))))
            pending: dict[Future[list[str]], list[str]] = {}
            try:
                while True:
                    while len(pending) < translation_pool.max_slots:
                        chunk = next(queue, None)
                        if chunk is None:
                            break
                        future = translation_pool.executor.submit(
                            _translate_chunk_resilient, chunk, base_url=base_url, model=model,
                            client=active_client, max_retries=max_retries, context_lines=0,
                            semaphore=semaphore, gpu_gate=gpu_gate, glossary=active_glossary,
                        )
                        pending[future] = chunk
                    if not pending:
                        break
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        all_pairs.append((pending.pop(future), future.result()))
                        if progress_callback is not None:
                            progress_callback(len(all_pairs), total_chunks)
            finally:
                for future in pending:
                    future.cancel()
                running = [future for future in pending if not future.cancelled()]
                if running:
                    wait(running)
        elif chunks:
            pool_ctx = translation_pool.enter_file() if translation_pool is not None else nullcontext()
            with pool_ctx:
                first_exc: Exception | None = None
                try:
                    if translation_pool is not None:
                        translation_pool.acquire_primary_worker()
                    try:
                        run_range(chunks)
                    except Exception as exc:
                        first_exc = exc
                    idx = 0
                    while True:
                        with local_lock:
                            if idx >= len(futures):
                                break
                            fut = futures[idx]
                            idx += 1
                        try:
                            fut.result()
                        except Exception as exc:
                            abort_event.set()
                            if first_exc is None:
                                first_exc = exc
                finally:
                    if executor is not None:
                        executor.shutdown(wait=True)
                if first_exc is not None:
                    raise first_exc

        for chunk, translated in all_pairs:
            translations.update(zip(chunk, translated))
    finally:
        if owns_client:
            active_client.close()

    translated_texts = [translations[text] for text in source_texts]
    replaced = replace_block_text(blocks, translated_texts)
    validate_same_timing(blocks, replaced)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_target = target.with_name(f"{target.name}.tmp")
    try:
        write_srt_file(tmp_target, replaced)
        tmp_target.replace(target)
    except Exception:
        if tmp_target.exists():
            tmp_target.unlink()
        raise
    return target


def _translate_chunk_resilient(
    texts: Sequence[str],
    *,
    base_url: str,
    model: str,
    client: httpx.Client | None,
    max_retries: int,
    history: tuple[Sequence[str], Sequence[str]] | None = None,
    context_lines: int = 0,
    semaphore: threading.Semaphore | None = None,
    gpu_gate: GpuPhaseGate | None = None,
    glossary: Mapping[str, str] | None = None,
) -> list[str]:
    try:
        retry_kwargs = {}
        if history is not None:
            retry_kwargs["history"] = history
        if semaphore is not None:
            retry_kwargs["semaphore"] = semaphore
        if gpu_gate is not None:
            retry_kwargs["gpu_gate"] = gpu_gate
        if glossary:
            retry_kwargs["glossary"] = glossary
        return _translate_chunk_with_retry(
            texts,
            base_url=base_url,
            model=model,
            client=client,
            max_retries=max_retries,
            **retry_kwargs,
        )
    except OpenAICompatibleError:
        if len(texts) <= 1:
            raise
        midpoint = len(texts) // 2
        left_src = texts[:midpoint]
        right_src = texts[midpoint:]
        left_out = _translate_chunk_resilient(
            left_src,
            base_url=base_url,
            model=model,
            client=client,
            max_retries=max_retries,
            history=None,
            context_lines=0,
            semaphore=semaphore,
            gpu_gate=gpu_gate,
            glossary=glossary,
        )
        right_out = _translate_chunk_resilient(
            right_src,
            base_url=base_url,
            model=model,
            client=client,
            max_retries=max_retries,
            history=None,
            context_lines=0,
            semaphore=semaphore,
            gpu_gate=gpu_gate,
            glossary=glossary,
        )
        return left_out + right_out


def _translate_chunk_with_retry(
    texts: Sequence[str],
    *,
    base_url: str,
    model: str,
    client: httpx.Client | None,
    max_retries: int,
    history: tuple[Sequence[str], Sequence[str]] | None = None,
    semaphore: threading.Semaphore | None = None,
    gpu_gate: GpuPhaseGate | None = None,
    glossary: Mapping[str, str] | None = None,
) -> list[str]:
    last_error: OpenAICompatibleError | None = None
    for attempt in range(max_retries):
        try:
            # Raise the penalty and drop prior history on retry so a degenerate loop is not replayed.
            effective_history = history if attempt == 0 else None
            sem_ctx = semaphore if semaphore is not None else nullcontext()
            gate_ctx = gpu_gate.shared() if gpu_gate is not None else nullcontext()
            extra = {"glossary": glossary} if glossary else {}
            # Acquire semaphore outside gpu_gate so a waiting ASR writer drains only active HTTP calls.
            with sem_ctx:
                with gate_ctx:
                    return chat_completion_json_array(
                        base_url=base_url,
                        model=model,
                        texts=texts,
                        client=client,
                        frequency_penalty=DEFAULT_FREQUENCY_PENALTY + DEFAULT_RETRY_STEP * attempt,
                        history=effective_history,
                        **extra,
                    )
        except OpenAICompatibleError as exc:
            last_error = exc
    assert last_error is not None
    raise last_error


def _chunks(items: Sequence[str], size: int) -> list[list[str]]:
    if size < 1:
        raise ValueError("max_blocks must be >= 1")
    return [list(items[index : index + size]) for index in range(0, len(items), size)]


def _partition_contiguous(chunks: list[list[str]], parts: int) -> list[list[list[str]]]:
    n = len(chunks)
    parts = max(1, min(parts, n))
    base, extra = divmod(n, parts)
    slices: list[list[list[str]]] = []
    start = 0
    for idx in range(parts):
        size = base + (1 if idx < extra else 0)
        slices.append(chunks[start : start + size])
        start += size
    return slices
