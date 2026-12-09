from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import threading

import httpx

from .openai_compatible import (
    DEFAULT_FREQUENCY_PENALTY,
    DEFAULT_HISTORY_MAX_LINES,
    OpenAICompatibleError,
    chat_completion_json_array,
)
from .srt_utils import parse_srt_file, replace_block_text, validate_same_timing, write_srt_file

DEFAULT_RETRY_STEP = 0.15


class SharedTranslationPool:
    """Shared keep-alive HTTP client and slot-aligned concurrency gate across files and chunks."""

    def __init__(self, *, max_slots: int = 6, timeout: float = 120.0, client: httpx.Client | None = None) -> None:
        self.max_slots = max(1, int(max_slots))
        self.semaphore = threading.Semaphore(self.max_slots)
        self._owns_client = client is None
        limits = httpx.Limits(
            max_connections=self.max_slots + 2,
            max_keepalive_connections=self.max_slots + 2,
        )
        self.client = client or httpx.Client(timeout=timeout, limits=limits)
        self._lock = threading.Lock()
        self._active_files = 0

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

    def close(self) -> None:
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

    def run_slice(slice_chunks: list[list[str]]) -> list[tuple[list[str], list[str]]]:
        pairs: list[tuple[list[str], list[str]]] = []
        history: tuple[list[str], list[str]] | None = None
        for chunk in slice_chunks:
            translated = _translate_chunk_resilient(
                chunk,
                base_url=base_url,
                model=model,
                client=active_client,
                max_retries=max_retries,
                history=history if context_lines > 0 else None,
                context_lines=context_lines,
                semaphore=semaphore,
            )
            pairs.append((chunk, translated))
            if context_lines > 0 and chunk:
                history = (chunk[-context_lines:], translated[-context_lines:])
        return pairs

    try:
        if translation_pool is not None and len(chunks) > 1:
            with translation_pool.enter_file() as slice_budget:
                workers = max(1, min(len(chunks), slice_budget))
                if workers == 1:
                    all_pairs = run_slice(chunks)
                else:
                    slices = _partition_contiguous(chunks, workers)
                    with ThreadPoolExecutor(max_workers=len(slices), thread_name_prefix="asmr-translate") as executor:
                        futures = [executor.submit(run_slice, part) for part in slices]
                        all_pairs = [pair for fut in futures for pair in fut.result()]
        elif translation_pool is not None:
            with translation_pool.enter_file():
                all_pairs = run_slice(chunks)
        else:
            all_pairs = run_slice(chunks)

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
) -> list[str]:
    try:
        retry_kwargs = {}
        if history is not None:
            retry_kwargs["history"] = history
        if semaphore is not None:
            retry_kwargs["semaphore"] = semaphore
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
) -> list[str]:
    last_error: OpenAICompatibleError | None = None
    for attempt in range(max_retries):
        try:
            # Raise the penalty and drop prior history on retry so a degenerate loop is not replayed.
            effective_history = history if attempt == 0 else None
            if semaphore is not None:
                with semaphore:
                    return chat_completion_json_array(
                        base_url=base_url,
                        model=model,
                        texts=texts,
                        client=client,
                        frequency_penalty=DEFAULT_FREQUENCY_PENALTY + DEFAULT_RETRY_STEP * attempt,
                        history=effective_history,
                    )
            return chat_completion_json_array(
                base_url=base_url,
                model=model,
                texts=texts,
                client=client,
                frequency_penalty=DEFAULT_FREQUENCY_PENALTY + DEFAULT_RETRY_STEP * attempt,
                history=effective_history,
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
