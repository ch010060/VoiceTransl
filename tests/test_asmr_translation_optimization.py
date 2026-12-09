"""Unit tests for translation slot concurrency, bounded multi-turn context, and source-aware quotes."""
from __future__ import annotations

import json
import threading
import time

import httpx

from scripts.asmr_transcribe_lib.openai_compatible import (
    SAKURA_USER_PREFIX,
    _bounded_history_messages,
    parse_translation_content,
    probe_server_slots,
)
from scripts.asmr_transcribe_lib.translation import SharedTranslationPool, translate_srt_to_simplified


def _write_srt(path, lines: list[str]) -> None:
    blocks = []
    for i, text in enumerate(lines, start=1):
        blocks.append(f"{i}\n00:00:{i:02d},000 --> 00:00:{i:02d},500\n{text}\n")
    path.write_text("\n".join(blocks), encoding="utf-8")


def test_source_aware_quote_stripping_preserves_intentional_source_quotes():
    out = parse_translation_content(
        "「你好」\n『心聲』\n「被多加的引號」\n\"quoted\"",
        expected_count=4,
        source_texts=["「こんにちは」", "『心の声』", "普通の台詞", "普通の台詞2"],
    )
    assert out == ["「你好」", "『心聲』", "被多加的引號", "quoted"]
    # Backward compatibility when source_texts is omitted
    assert parse_translation_content("「你好」", expected_count=1) == ["你好"]


def test_bounded_history_messages_respects_line_and_char_caps():
    src = [f"原文{i}" * 15 for i in range(6)]
    dst = [f"譯文{i}" * 15 for i in range(6)]
    msgs = _bounded_history_messages((src, dst), max_lines=4, max_chars=200)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user" and msgs[1]["role"] == "assistant"
    user_lines = msgs[0]["content"].removeprefix(SAKURA_USER_PREFIX).splitlines()
    asst_lines = msgs[1]["content"].splitlines()
    assert len(user_lines) == len(asst_lines) <= 4
    # Must keep the most recent lines
    assert user_lines[-1] == src[-1]

    # Even the first (most recent) history pair must be omitted if it alone exceeds max_chars
    oversized = _bounded_history_messages((["あ" * 200], ["啊" * 200]), max_lines=4, max_chars=300)
    assert oversized == []


def test_translate_bench_retry_wrapper_accepts_history_and_semaphore(tmp_path, monkeypatch):
    import scripts.asmr_translate_bench as bench

    srt = tmp_path / "sample-transcribe.srt"
    _write_srt(srt, ["一行目", "二行目", "三行目", "四行目"])
    calls = []

    def fake_chat(*, base_url, model, texts, client=None, frequency_penalty=0.1, history=None):
        calls.append((list(texts), history is not None))
        return [f"譯:{t}" for t in texts]

    monkeypatch.setattr(bench, "_original_chat", fake_chat)
    res = bench.run_variant("test", chunk=2, retry_mismatch=False, files=[srt], out_dir=tmp_path / "out", workers=1)
    assert res["files_ok"] == 1
    assert res["requests"] == 2
    assert calls[1][1] is True  # second chunk received history through bench retry wrapper
    assert bench.tr._translate_chunk_with_retry is bench._original_retry


def test_probe_server_slots_parses_props_and_handles_failures():
    def ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/props"
        return httpx.Response(200, json={"total_slots": 6})

    with httpx.Client(transport=httpx.MockTransport(ok_handler)) as client:
        assert probe_server_slots("http://127.0.0.1:8080/v1", client=client) == 6

    def err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    with httpx.Client(transport=httpx.MockTransport(err_handler)) as client:
        assert probe_server_slots("http://127.0.0.1:8080/v1", client=client) is None
    assert probe_server_slots("not-a-url") is None


def test_shared_pool_parallelizes_single_file_slices_and_respects_semaphore(tmp_path):
    source = tmp_path / "long-transcribe.srt"
    target = tmp_path / "long-translate.srt"
    _write_srt(source, [f"台詞{i}" for i in range(1, 25)])  # 24 lines -> 6 chunks of 4

    in_flight = 0
    max_in_flight = 0
    lock = threading.Lock()
    history_seen = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, max_in_flight, history_seen
        body = json.loads(request.content.decode("utf-8"))
        msgs = body["messages"]
        with lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            if len(msgs) > 2:
                history_seen += 1
        time.sleep(0.05)
        lines = msgs[-1]["content"].removeprefix(SAKURA_USER_PREFIX).splitlines()
        with lock:
            in_flight -= 1
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "\n".join(f"ZH:{line}" for line in lines)}, "finish_reason": "stop"}]
        })

    client = httpx.Client(transport=httpx.MockTransport(handler))
    pool = SharedTranslationPool(max_slots=3, client=client)
    try:
        translate_srt_to_simplified(
            source, target, base_url="http://127.0.0.1:8080/v1", model="sakura",
            max_blocks=4, context_lines=2, translation_pool=pool,
        )
    finally:
        pool.close()
        client.close()

    # 6 chunks split into 3 contiguous slices of 2 chunks -> max concurrency = 3, each slice's 2nd chunk has history!
    assert max_in_flight >= 2 and max_in_flight <= 3
    assert history_seen == 3
    text = target.read_text(encoding="utf-8")
    assert "ZH:台詞1" in text and "ZH:台詞24" in text


def test_retry_drops_history_on_second_attempt_and_splits_after_two_failures(tmp_path):
    source = tmp_path / "retry-transcribe.srt"
    target = tmp_path / "retry-translate.srt"
    _write_srt(source, ["一行目", "二行目", "三行目", "四行目"])

    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        lines = body["messages"][-1]["content"].removeprefix(SAKURA_USER_PREFIX).splitlines()
        calls.append((len(lines), len(body["messages"]), body["frequency_penalty"]))
        # Fail every 2-line request on chunk 2 so it retries once (dropping history), then binary splits to 1+1
        if lines == ["三行目", "四行目"]:
            return httpx.Response(200, json={"choices": [{"message": {"content": "bad single line"}, "finish_reason": "stop"}]})
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "\n".join(f"中:{l}" for l in lines)}, "finish_reason": "stop"}]
        })

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        translate_srt_to_simplified(
            source, target, base_url="http://127.0.0.1:8080/v1", model="sakura",
            client=client, max_blocks=2, context_lines=2,
        )

    # Chunk 1 succeeded (2 lines, 2 msgs); Chunk 2 attempt 0 had history (4 msgs), attempt 1 dropped history (2 msgs), then split into 1+1!
    assert calls[0][0] == 2 and calls[0][1] == 2
    assert calls[1][0] == 2 and calls[1][1] == 4
    assert calls[2][0] == 2 and calls[2][1] == 2 and calls[2][2] > calls[1][2]
    assert [c[0] for c in calls[3:]] == [1, 1]
    assert "中:四行目" in target.read_text(encoding="utf-8")
