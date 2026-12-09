"""Unit and integration tests for zero-input Work prompt extraction and expanded correction configs."""
from __future__ import annotations

from pathlib import Path

from scripts.asmr_transcribe_lib.gui_execution import run_plan
from scripts.asmr_transcribe_lib.gui_plan import build_execution_plan
from scripts.asmr_transcribe_lib.transcript_corrections import (
    apply_default_traditional_chinese_corrections,
    apply_default_transcript_corrections,
)
from scripts.asmr_transcribe_lib.work_prompt import build_work_initial_prompt, extract_work_vocabulary

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_extract_work_vocabulary_extracts_names_and_filters_cv_and_noise():
    terms = extract_work_vocabulary(
        "RJ01605194 ぷにぷにサキュバス×2の搾精ハーレム (CV. 月野夕紀,花杜めい)",
        [
            "♡トラック01『家畜ルーティーン(プロローグ)』.flac",
            "♡トラック02『ティファニー、クロエの両乳首舐め&W足コキ』.flac",
            "♡トラック02『ティファニー、クロエの両乳首舐め&W足コキ』（SEなし）.flac",
            "♡トラック03『ティファニーと正常位&クロエの乳首しゃぶり』.flac",
            "月野夕紀様フリートーク.flac",
        ],
    )
    assert terms == ("ティファニー", "クロエ")

    honorific = extract_work_vocabulary(
        "RJ01498803 作品タイトル (CV. 花月さや)",
        ["トラック3_敦矢様とシた時のこと.wav", "トラック4_おじ様負けちゃう.wav"],
    )
    assert honorific == ("敦矢様",)


def test_build_work_initial_prompt_respects_disabled_and_deduplicates():
    assert build_work_initial_prompt(None, "work", ["アリス.wav", "アリス2.wav"]) is None
    base = "日本語の音声作品です。アリスが登場します。"
    enriched = build_work_initial_prompt(base, "work", ["アリスとシオン1.wav", "アリスとシオン2.wav"])
    assert enriched == base + "固有名詞：シオン。"


def test_run_plan_biases_prompt_per_work_without_cross_work_leakage(tmp_path):
    lib = tmp_path / "lib"
    w1 = lib / "RJ100001 WorkA (CV. テスト声優)"
    w2 = lib / "RJ100002 WorkB"
    w1.mkdir(parents=True)
    w2.mkdir(parents=True)
    (w1 / "01_ティファニーとクロエ.flac").write_bytes(b"a")
    (w1 / "02_ティファニーとクロエ2.flac").write_bytes(b"b")
    (w2 / "01_普通のトラック.flac").write_bytes(b"c")

    plan = build_execution_plan(lib, mode="transcribe_only")
    seen_prompts: dict[str, str | None] = {}

    def fake_asr(*, audio_path, transcribe_srt_path, config, **_kw):
        seen_prompts[Path(audio_path).name] = config.initial_prompt
        Path(transcribe_srt_path).write_text("1\n00:00:00,000 --> 00:00:01,000\nテスト。\n", encoding="utf-8")
        return Path(transcribe_srt_path)

    outcomes = run_plan(plan, project_root=PROJECT_ROOT, transcriber=fake_asr, translator=None, opencc_converter=lambda s, t: t)
    assert all(o.status == "transcribed" for o in outcomes)
    assert "ティファニー" in (seen_prompts["01_ティファニーとクロエ.flac"] or "")
    assert "クロエ" in (seen_prompts["01_ティファニーとクロエ.flac"] or "")
    assert "ティファニー" not in (seen_prompts["01_普通のトラック.flac"] or "")

    # no_asmr_prompt=True keeps initial_prompt=None
    plan_no_prompt = build_execution_plan(lib, mode="transcribe_only", settings={"no_asmr_prompt": True})
    seen_none = []

    def fake_asr_none(*, audio_path, transcribe_srt_path, config, **_kw):
        seen_none.append(config.initial_prompt)
        Path(transcribe_srt_path).write_text("1\n00:00:00,000 --> 00:00:01,000\nテスト。\n", encoding="utf-8")
        return Path(transcribe_srt_path)

    for p in lib.rglob("*-transcribe.srt"):
        p.unlink()
    plan_no_prompt = build_execution_plan(lib, mode="transcribe_only", settings={"no_asmr_prompt": True})
    run_plan(plan_no_prompt, project_root=PROJECT_ROOT, transcriber=fake_asr_none, translator=None, opencc_converter=lambda s, t: t)
    assert seen_none and all(p is None for p in seen_none)


def test_expanded_japanese_and_traditional_chinese_correction_rules(tmp_path):
    ja_srt = tmp_path / "ja.srt"
    ja_srt.write_text(
        "1\n00:00:01,000 --> 00:00:02,000\nコムの中にある精液で祝杯ですか?\n\n"
        "2\n00:00:03,000 --> 00:00:04,000\n三三駆動?\n\n"
        "3\n00:00:05,000 --> 00:00:06,000\n指と指の間まで必要に舐めた。\n\n"
        "4\n00:00:07,000 --> 00:00:08,000\n口に吹くんだり。\n\n"
        "5\n00:00:09,000 --> 00:00:10,000\n必要になる書類。\n",
        encoding="utf-8",
    )
    apply_default_transcript_corrections(ja_srt, project_root=PROJECT_ROOT)
    ja_out = ja_srt.read_text(encoding="utf-8")
    assert "ゴムの中にある精液で祝杯ですか?" in ja_out
    assert "三三九度?" in ja_out
    assert "執拗に舐めた。" in ja_out
    assert "口に含んだり。" in ja_out
    assert "必要になる書類。" in ja_out  # non-ASMR context untouched

    tw_srt = tmp_path / "tw.srt"
    tw_srt.write_text(
        "1\n00:00:01,000 --> 00:00:02,000\n你在這裏乾嘛呢？為甚麼不說話？\n\n"
        "2\n00:00:03,000 --> 00:00:04,000\n我們乾杯吧，別占便宜！\n\n"
        "3\n00:00:05,000 --> 00:00:06,000\n用力乾死你的小穴。\n",
        encoding="utf-8",
    )
    apply_default_traditional_chinese_corrections(tw_srt, project_root=PROJECT_ROOT)
    tw_out = tw_srt.read_text(encoding="utf-8")
    assert "你在這裡幹嘛呢？為什麼不說話？" in tw_out
    assert "我們乾杯吧，別佔便宜！" in tw_out  # 乾杯 preserved!
    assert "用力幹死你的小穴。" in tw_out
