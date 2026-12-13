"""Unit and integration tests for zero-input per-Work Sakura auto-glossary."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time

import httpx
import pytest

from scripts.asmr_transcribe_lib.gui_execution import run_plan
from scripts.asmr_transcribe_lib.gui_plan import build_execution_plan
from scripts.asmr_transcribe_lib.openai_compatible import (
    OpenAICompatibleError,
    SAKURA_GLOSSARY_PREFIX,
    SAKURA_GLOSSARY_USER_PREFIX,
    SAKURA_QWEN3_MODEL,
    SAKURA_USER_PREFIX,
    chat_completion_json_array,
    resolve_sakura_glossary,
)
from scripts.asmr_transcribe_lib.srt_utils import parse_srt_file
from scripts.asmr_transcribe_lib.translation import (
    GpuPhaseGate,
    SharedTranslationPool,
    translate_srt_to_simplified,
)
from scripts.asmr_transcribe_lib.work_prompt import (
    extract_srt_glossary_terms,
    normalize_glossary_term,
)


def _write_srt(path: Path, lines: list[str]) -> Path:
    blocks = [
        f"{i}\n00:00:{i * 2:02d},000 --> 00:00:{i * 2 + 1:02d},500\n{text}\n"
        for i, text in enumerate(lines, start=1)
    ]
    path.write_text("\n".join(blocks), encoding="utf-8")
    return path


def test_normalize_and_extract_srt_glossary_terms():
    assert normalize_glossary_term("メンデル様") == "メンデル"
    assert normalize_glossary_term("ティファニー様") == "ティファニー"
    assert normalize_glossary_term("敦矢様") == "敦矢様"
    assert normalize_glossary_term("アリス") == "アリス"

    lines = [
        "メンデル様、こちらへ。",
        "メンデル様のお願いなら何でも。",
        "お兄様、こっち向いて。",
        "ご主人様、お疲れ様です。",
        "一度だけ出たミカ様。",
        "ティファニー様のためです。",
        "はい、ティファニー様。",
    ]
    terms = extract_srt_glossary_terms(lines, existing_terms=("ティファニー", "クロエ"))
    assert terms == ("ティファニー", "クロエ", "メンデル")


def test_resolve_sakura_glossary_sanitizes_and_rejects_bad_entries():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][-1]["content"]
        assert "「アリス」" in user_msg and "「シオン」" in user_msg
        return httpx.Response(
            200,
            json={
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "content": "「爱丽丝」\n「席恩。」\n解释：不能放进去\n坏->箭头\n「ミカ」"
                    },
                }]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        resolved = resolve_sakura_glossary(
            base_url="http://127.0.0.1:8080/v1",
            model=SAKURA_QWEN3_MODEL,
            terms=["アリス", "シオン", "ミカ", "ナナ", "ユキ"],
            client=client,
        )
    finally:
        client.close()
    assert resolved == {"アリス": "爱丽丝", "シオン": "席恩"}


def test_resolve_sakura_glossary_truncation_raises():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "length", "message": {"content": "爱丽丝"}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(OpenAICompatibleError):
            resolve_sakura_glossary(
                base_url="http://127.0.0.1:8080/v1",
                model=SAKURA_QWEN3_MODEL,
                terms=["アリス"],
                client=client,
            )
    finally:
        client.close()


@pytest.mark.parametrize(
    "response_kwargs",
    [
        {"content": b"not-valid-json", "headers": {"content-type": "application/json"}},
        {"json": {"choices": [{"finish_reason": "stop", "message": {"content": None}}]}},
        {"json": {"choices": [{"finish_reason": "stop", "message": {"content": ["爱丽丝"]}}]}},
    ],
)
def test_resolve_sakura_glossary_malformed_response_normalizes_and_falls_back(
    tmp_path: Path, response_kwargs: dict
):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = body["messages"][-1]["content"]
        if "专有名词或人名" in prompt:
            return httpx.Response(200, **response_kwargs)
        src_lines = [line for line in prompt.splitlines() if line.startswith("「")]
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": "\n".join(src_lines)}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(OpenAICompatibleError):
            resolve_sakura_glossary(
                base_url="http://127.0.0.1:8080/v1",
                model=SAKURA_QWEN3_MODEL,
                terms=["アリス"],
                client=client,
            )
        srt_in = _write_srt(tmp_path / "in.srt", ["アリスだよ。"])
        srt_out = tmp_path / "out.srt"
        translate_srt_to_simplified(
            srt_in,
            srt_out,
            base_url="http://127.0.0.1:8080/v1",
            model=SAKURA_QWEN3_MODEL,
            client=client,
            max_blocks=10,
            work_id="work_bad_json",
            work_terms=("アリス",),
        )
        assert len(parse_srt_file(srt_out)) == 1
    finally:
        client.close()


def test_chat_completion_injects_only_matching_chunk_glossary():
    seen_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_prompts.append(body["messages"][-1]["content"])
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": "「好的」"}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    glossary = {"シオン": "席恩", "アリス": "爱丽丝", "bad->key": "ignored", "ok": "bad\nval"}
    try:
        # Chunk mentioning only シオン gets only シオン->席恩.
        chat_completion_json_array(
            base_url="http://127.0.0.1:8080/v1",
            model=SAKURA_QWEN3_MODEL,
            texts=["シオン、こっち来て。"],
            client=client,
            glossary=glossary,
        )
        # Chunk mentioning no glossary term uses the exact unmodified baseline prompt.
        chat_completion_json_array(
            base_url="http://127.0.0.1:8080/v1",
            model=SAKURA_QWEN3_MODEL,
            texts=["静かにしようね。"],
            client=client,
            glossary=glossary,
        )
    finally:
        client.close()

    assert seen_prompts[0].startswith(f"{SAKURA_GLOSSARY_PREFIX}シオン->席恩\n{SAKURA_GLOSSARY_USER_PREFIX}\n「シオン、こっち来て。」")
    assert "アリス" not in seen_prompts[0]
    assert seen_prompts[1] == f"{SAKURA_USER_PREFIX}\n「静かにしようね。」"


def test_pool_single_flight_work_isolation_and_graceful_fallback(tmp_path: Path):
    glossary_calls: list[str] = []
    translate_prompts: list[str] = []
    gate = GpuPhaseGate()
    lock = threading.Lock()

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = body["messages"][-1]["content"]
        if "专有名词或人名" in prompt:
            time.sleep(0.03)
            with lock:
                glossary_calls.append(prompt)
            if "FAILTERM" in prompt:
                return httpx.Response(500, text="server error")
            lines = [line.strip("「」") for line in prompt.splitlines()[1:]]
            mapping = {"シオン": "席恩", "クロエ": "克萝伊", "アリス": "爱丽丝"}
            reply = "\n".join(f"「{mapping.get(line, line)}」" for line in lines)
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": reply}}]})
        with lock:
            translate_prompts.append(prompt)
        src_lines = [line for line in prompt.splitlines() if line.startswith("「")]
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": "\n".join(src_lines)}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    pool = SharedTranslationPool(max_slots=4, client=client, gpu_gate=gate)
    try:
        srt_a1 = _write_srt(tmp_path / "a1.srt", ["シオンだよ。", "静かだね。"])
        srt_a2 = _write_srt(tmp_path / "a2.srt", ["シオンとアリスだよ。"])
        srt_b1 = _write_srt(tmp_path / "b1.srt", ["クロエだよ。"])
        srt_fail = _write_srt(tmp_path / "fail.srt", ["FAILTERMだよ。"])
        srt_clean = _write_srt(tmp_path / "clean.srt", ["雨が降ってきた。"])

        # Concurrent tracks in Work A resolve glossary only ONCE and share it.
        t1 = threading.Thread(
            target=translate_srt_to_simplified,
            args=(srt_a1, tmp_path / "a1.out.srt"),
            kwargs=dict(
                base_url="http://127.0.0.1:8080/v1", model=SAKURA_QWEN3_MODEL, max_blocks=10,
                translation_pool=pool, work_id="work_a", work_terms=("アリス", "シオン"),
            ),
        )
        t2 = threading.Thread(
            target=translate_srt_to_simplified,
            args=(srt_a2, tmp_path / "a2.out.srt"),
            kwargs=dict(
                base_url="http://127.0.0.1:8080/v1", model=SAKURA_QWEN3_MODEL, max_blocks=10,
                translation_pool=pool, work_id="work_a", work_terms=("アリス", "シオン"),
            ),
        )
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        # Work B gets its own isolated glossary (never sees Work A's シオン/アリス).
        translate_srt_to_simplified(
            srt_b1, tmp_path / "b1.out.srt",
            base_url="http://127.0.0.1:8080/v1", model=SAKURA_QWEN3_MODEL, max_blocks=10,
            translation_pool=pool, work_id="work_b", work_terms=("クロエ",),
        )

        # Glossary resolution HTTP 500 must degrade gracefully and still finish translating the track.
        translate_srt_to_simplified(
            srt_fail, tmp_path / "fail.out.srt",
            base_url="http://127.0.0.1:8080/v1", model=SAKURA_QWEN3_MODEL, max_blocks=10,
            translation_pool=pool, work_id="work_fail", work_terms=("FAILTERM",),
        )

        # Track mentioning zero candidate terms makes zero glossary calls.
        before_clean = len(glossary_calls)
        translate_srt_to_simplified(
            srt_clean, tmp_path / "clean.out.srt",
            base_url="http://127.0.0.1:8080/v1", model=SAKURA_QWEN3_MODEL, max_blocks=10,
            translation_pool=pool, work_id="work_a", work_terms=("アリス", "シオン"),
        )
        assert len(glossary_calls) == before_clean

        # Later track of same Work mentioning an already-cached term once without honorific
        # reuses the cached glossary with zero extra HTTP calls.
        srt_a3 = _write_srt(tmp_path / "a3.srt", ["シオンが笑った。"])
        translate_srt_to_simplified(
            srt_a3, tmp_path / "a3.out.srt",
            base_url="http://127.0.0.1:8080/v1", model=SAKURA_QWEN3_MODEL, max_blocks=10,
            translation_pool=pool, work_id="work_a", work_terms=(),
        )
        assert len(glossary_calls) == before_clean
    finally:
        pool.close()
        client.close()

    # Exactly 3 glossary resolution calls: 1 for work_a (shared across a1 & a2), 1 for work_b, 1 for work_fail.
    assert len(glossary_calls) == 3
    b_prompts = [p for p in translate_prompts if "クロエだよ。" in p]
    assert len(b_prompts) == 1
    assert "クロエ->克萝伊" in b_prompts[0] and "シオン" not in b_prompts[0]
    a3_prompts = [p for p in translate_prompts if "シオンが笑った。" in p]
    assert len(a3_prompts) == 1 and "シオン->席恩" in a3_prompts[0]
    assert len(parse_srt_file(tmp_path / "fail.out.srt")) == 1


def test_run_plan_forwards_work_terms_to_translator(tmp_path: Path):
    work_dir = tmp_path / "library" / "RJ01423145 アリスとシオンの物語"
    work_dir.mkdir(parents=True)
    (work_dir / "01_アリスとシオン.wav").write_bytes(b"audio1")
    (work_dir / "02_アリスとシオン続編.wav").write_bytes(b"audio2")

    plan = build_execution_plan(tmp_path / "library", mode="full")
    received: list[tuple[str | None, tuple[str, ...]]] = []

    def fake_transcriber(*, transcribe_srt_path, **kwargs):
        _write_srt(Path(transcribe_srt_path), ["シオンとアリス。"])
        return transcribe_srt_path

    def fake_translator(source, target, *, progress_callback=None, work_id=None, work_terms=()):
        received.append((work_id, tuple(work_terms)))
        Path(target).write_bytes(Path(source).read_bytes())
        return target

    def fake_opencc(source, target):
        Path(target).write_bytes(Path(source).read_bytes())
        return target

    outcomes = run_plan(
        plan,
        project_root=tmp_path,
        transcriber=fake_transcriber,
        translator=fake_translator,
        opencc_converter=fake_opencc,
    )
    assert all(o.status == "success" for o in outcomes)
    assert len(received) == 2
    assert all(wid == plan.works[0].work_id for wid, _ in received)
    assert all(set(terms) == {"アリス", "シオン"} for _, terms in received)
