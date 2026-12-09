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
    assert defaults["translate_chunk_size"] == 20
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
    assert plan.settings["translate_chunk_size"] == 20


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
