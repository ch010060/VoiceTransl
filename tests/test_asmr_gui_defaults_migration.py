"""Unit tests for optimized GUI defaults and one-time legacy QSettings migration."""
from __future__ import annotations

from scripts.asmr_gui.settings import default_settings
from scripts.asmr_gui.window import _SETTINGS_SCHEMA_VERSION, _migrate_saved_settings
from scripts.asmr_transcribe_lib.gui_plan import build_execution_plan


def test_gui_defaults_enable_all_optimized_settings(tmp_path):
    defaults = default_settings()
    assert defaults["transcribe_backend"] == "native"
    assert defaults["fast_transcribe"] is True
    assert defaults["transcribe_batch_size"] == 12
    assert defaults["translate_chunk_size"] == 10
    assert defaults["parallel"] == 7
    assert defaults["transcribe_parallel"] == 1
    assert defaults["no_asmr_prompt"] is False

    work = tmp_path / "w1"
    work.mkdir()
    (work / "track01.wav").write_bytes(b"wav")
    plan = build_execution_plan(tmp_path, skip_existing_subtitles=True)
    assert plan.settings["transcribe_backend"] == "native"
    assert plan.settings["parallel"] == 7
    assert plan.settings["transcribe_batch_size"] == 12
    assert plan.settings["translate_chunk_size"] == 10


def test_legacy_qsettings_migrates_once_without_overwriting_explicit_v2_choices():
    # Unversioned pre-optimization saved settings upgrade xxl->native and parallel 5->7, preserving custom fields
    legacy = {"transcribe_backend": "xxl", "parallel": 5, "transcribe_batch_size": 16, "keep_intermediate_files": True}
    migrated, changed = _migrate_saved_settings(legacy, version=0)
    assert changed is True
    assert migrated == {
        "transcribe_backend": "native",
        "parallel": 7,
        "transcribe_batch_size": 16,
        "keep_intermediate_files": True,
    }

    # Explicit v2 choice of xxl / parallel=5 must be preserved untouched
    explicit_v2 = {"transcribe_backend": "xxl", "parallel": 5, "keep_intermediate_files": False}
    kept, changed_v2 = _migrate_saved_settings(explicit_v2, version=_SETTINGS_SCHEMA_VERSION)
    assert changed_v2 is False
    assert kept == explicit_v2


def test_v3_sakura_local_migration_preserves_explicit_choices():
    saved = dict(translate_model="sakura-14b-qwen2.5-v1.0-q4km.gguf", translate_chunk_size=20,
                 parallel=5, transcribe_backend="xxl")
    updated, changed = _migrate_saved_settings(saved, 2)
    assert changed and updated == dict(saved, translate_model="sakura-14b-qwen3-v2.0beta1-q4km.gguf",
                                       translate_chunk_size=10)
    assert _migrate_saved_settings(saved, 3) == (saved, False)
    assert _migrate_saved_settings(dict(saved, translate_chunk_size=12), 2)[0]["translate_chunk_size"] == 12
    for custom in (dict(saved, translate_model="custom"), dict(saved, translate_api="http://localhost:8888/v1")):
        assert _migrate_saved_settings(custom, 2)[0] == custom


def test_qwen3_dialogue_request_omits_history_and_preserves_source_quotes(tmp_path):
    import json
    import httpx
    from scripts.asmr_transcribe_lib.openai_compatible import chat_completion_json_array

    model = default_settings()["translate_model"]
    assert model == "sakura-14b-qwen3-v2.0beta1-q4km.gguf"
    assert build_execution_plan(tmp_path).settings["translate_model"] == model

    def respond(request):
        messages = json.loads(request.content)["messages"]
        assert len(messages) == 2
        assert messages[-1]["content"] == "将下面的日文文本翻译成中文：\n「雨 です」\n「「猫」」"
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                              "message": {"content": "「下雨了」\n「「貓」」"}}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = chat_completion_json_array(base_url="http://localhost/v1", model=model,
                                            texts=["雨\nです", "「猫」"], client=client,
                                            history=(["前"], ["之前"]))
    assert result == ["下雨了", "「貓」"]
