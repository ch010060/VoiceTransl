from concurrent.futures import ThreadPoolExecutor
import threading

import pytest

from scripts.asmr_transcribe_lib import translation as tr


def translate(root, pool, lines, progress=None):
    source = root / "source.srt"
    root.mkdir(exist_ok=True)
    source.write_text("".join(
        f"{i}\n00:00:{i:02},000 --> 00:00:{i:02},900\n{text}\n\n"
        for i, text in enumerate(lines, 1)
    ), encoding="utf-8")
    return tr.translate_srt_to_simplified(
        source, root / "out.srt", base_url="unused", model=tr.SAKURA_QWEN3_MODEL,
        max_blocks=1, translation_pool=pool, progress_callback=progress,
    )


def test_qwen3_longest_first_restores_cue_order(tmp_path, monkeypatch):
    calls, progress = [], []
    lines = ["a", "longest", "mid", "a"]

    def fake(chunk, **kwargs):
        assert kwargs.get("history") is None and kwargs["context_lines"] == 0
        calls.extend(chunk)
        return [chunk[0].upper()]

    monkeypatch.setattr(tr, "_translate_chunk_resilient", fake)
    pool = tr.SharedTranslationPool(max_slots=1)
    try:
        out = translate(tmp_path, pool, lines, lambda i, n: progress.append((i, n)))
        assert calls == ["longest", "mid", "a"]
        assert progress == [(0, 3), (1, 3), (2, 3), (3, 3)]
        blocks = tr.parse_srt_file(out)
        tr.validate_same_timing(tr.parse_srt_file(tmp_path / "source.srt"), blocks)
        assert [b.text[0] for b in blocks] == [line.upper() for line in lines]
    finally:
        pool.close()


def test_qwen3_concurrent_files_share_workers(tmp_path, monkeypatch):
    workers = set()
    lock = threading.Lock()
    barrier = threading.Barrier(2, timeout=5)

    def fake(chunk, **kwargs):
        with lock:
            workers.add(threading.get_ident())
        barrier.wait()
        return chunk

    monkeypatch.setattr(tr, "_translate_chunk_resilient", fake)
    pool = tr.SharedTranslationPool(max_slots=2)
    try:
        with ThreadPoolExecutor(2) as callers:
            jobs = [callers.submit(translate, tmp_path / name, pool, ["a", "b"])
                    for name in ("first", "second")]
            assert all(job.result().exists() for job in jobs)
        assert len(workers) == 2
    finally:
        pool.close()


@pytest.mark.parametrize("failure", ["request", "progress"])
def test_qwen3_failure_stops_submission_and_pool_remains_usable(tmp_path, monkeypatch, failure):
    calls = []

    def fake(chunk, **kwargs):
        calls.extend(chunk)
        if failure == "request" and chunk == ["long"]:
            raise RuntimeError("request")
        return chunk

    def progress(done, total):
        if done and failure == "progress":
            raise RuntimeError("progress")

    monkeypatch.setattr(tr, "_translate_chunk_resilient", fake)
    pool = tr.SharedTranslationPool(max_slots=1)
    try:
        with pytest.raises(RuntimeError, match=failure):
            translate(tmp_path, pool, ["a", "long", "b"], progress)
        assert calls == ["long"]
        assert not list(tmp_path.glob("out.srt*"))
        assert translate(tmp_path, pool, ["next"]).exists()
    finally:
        pool.close()
