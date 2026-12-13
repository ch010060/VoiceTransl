"""GUI P0 rescue. No production audio, network, or model downloads."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from scripts.asmr_transcribe_lib import stereo_rescue as sr
from scripts.asmr_transcribe_lib.cli import DEFAULT_ASMR_INITIAL_PROMPT
from scripts.asmr_transcribe_lib.gui_execution import run_plan
from scripts.asmr_transcribe_lib.gui_protocol import ProtocolError
from scripts.asmr_transcribe_lib.gui_results import (
    _verify_rescue, atomic_json, read_json, reconcile_run, resume_provenance, safe_ref,
)
from scripts.asmr_transcribe_lib.native_faster_whisper import PersistentNativeTranscriber
from scripts.asmr_transcribe_lib.runtime import CancellationToken, PipelineCancelled
from scripts.asmr_transcribe_lib.srt_utils import parse_srt, validate_same_timing
from test_asmr_gui_cleanup import prepare

PHRASE = DEFAULT_ASMR_INITIAL_PROMPT.split("。")[-2] + "。"
PARTS = ["窓から", "見える", "星だね。"]
SPANS = [(5, 7), (7, 9), (9, 11)]
WORDS = [[a, b-.1, t, .95] for (a, b), t in zip(SPANS, PARTS)]


def transcript(phrase=PHRASE, count=3):
    lines = ["静かに。"] + [phrase]*count + ["なで、なで、なで。"]
    return "\n\n".join(f"{i}\n00:00:{2*i+1:02},000 --> 00:00:{2*i+3:02},000\n{t}"
                       for i, t in enumerate(lines, 1)).encode() + b"\n"


def votes():
    return deepcopy([[[], [], [], []], [deepcopy(WORDS) for _ in range(4)]])


@pytest.mark.parametrize("phrase,count", [
    ("なで、なで、なで。", 6), ("元気になれ。", 4), ("ありがとうございます。", 3),
    ("大事な声。" + PHRASE, 3), ("大事な声。ご視聴ありがとうございました。", 1),
    ("おやすみなさい。", 3), ("よいしょ。", 5), ("どうして？", 3),
])
def test_non_targets_never_decode(phrase, count, monkeypatch):
    monkeypatch.setattr(sr, "_decode", lambda *args, **kwargs: pytest.fail("unexpected retry"))
    assert sr.rescue_stereo(transcript(phrase, count), None, None, lambda: None) is None


@pytest.mark.parametrize("case", ["silent", "conflict", "real", "low", "late", "empty",
                                 "disagree", "loop", "injection", "missing_vote"])
def test_do_not_replace_on_uncertainty(case):
    runs = votes()
    if case == "silent":
        runs[1] = runs[0]
    elif case == "conflict":
        other = [[a, b - .1, t, .95] for (a, b), t in zip(SPANS, ["別の", "言葉", "だよ。"])]
        runs[0] = [deepcopy(other) for _ in range(4)]
    elif case == "real":
        runs[1][1] = [[5, 6, PHRASE, .9]]
    elif case == "low":
        for w in runs[1][0]:
            w[3] = .1
    elif case == "late":
        runs[1][0][-1][1] = 12
    elif case == "empty":
        runs[1][0].pop()
    elif case == "disagree":
        runs[1][0][1][2] = "違う"
    elif case in ("loop", "injection"):
        for row in runs[1]:
            row[1][2] = "ああああ" if case == "loop" else "見\nえる"
    else:
        runs[1].pop()
    assert sr._select(runs, SPANS, sr._key(PHRASE), DEFAULT_ASMR_INITIAL_PROMPT) is None


def test_stereo_decode_and_checkpoint(tmp_path):
    audio = tmp_path / "clip.wav"
    sf.write(audio, np.tile([.1, -.1], (16000*16, 1)), 16000)
    calls = []

    def infer(clip, **kwargs):
        calls.append(kwargs)
        pad = 1 if len(clip) == 8*16000 else 5
        words = [SimpleNamespace(start=x-5+pad, end=y-5+pad, word=t, probability=p)
                 for x, y, t, p in WORDS] if clip.mean() < 0 else []
        return [SimpleNamespace(words=words)], None

    model = SimpleNamespace(transcribe=infer)
    raw = transcript()
    candidate, evidence = sr.rescue_stereo(raw, audio, model, lambda: None)
    assert len(calls) == 8 and [x["initial_prompt"] for x in calls[:2]] == [None, "静かに。"]
    assert evidence[0]["action"] == "replace" and evidence[0]["side"] == "R"
    assert sr.replay_rescue(raw, evidence) == candidate
    token = CancellationToken()
    token.cancel()
    with pytest.raises(PipelineCancelled):
        sr.rescue_stereo(raw, audio, model, token.checkpoint)
    # 3-channel audio is unsupported and must never be decoded or dropped.
    sf.write(audio, np.zeros((16000*16, 3), dtype="float32"), 16000)
    assert sr.rescue_stereo(raw, audio, model, lambda: None) is None


class FakeNative(PersistentNativeTranscriber):
    def __call__(self, *, transcribe_srt_path, **kwargs):
        Path(transcribe_srt_path).write_bytes(transcript())
        return transcribe_srt_path


@pytest.mark.parametrize("mode", ["full", "transcribe_only"])
def test_worker_publish_replay_and_cleanup(tmp_path, monkeypatch, mode):
    plan, store = prepare(tmp_path, mode=mode, names=("work/aa.wav", "work/aa.mp3"))
    monkeypatch.setattr(sr, "_decode", lambda *args: votes())
    forwarded = []

    def copy_stage(src, dest):
        forwarded.append(Path(src).read_bytes())
        dest.write_bytes(forwarded[-1])
        return dest

    outcomes = run_plan(plan, project_root=tmp_path, transcriber=FakeNative(project_root=tmp_path),
                        translator=copy_stage if mode == "full" else None, opencc_converter=copy_stage,
                        observer=store.observer, rescue_store=store.record_rescue,
                        intermediate_store=store.intermediate_cleanup.capture)
    result = store.finish(outcomes)
    assert result["outcome"] == "completed" and result["counts"]["copied"] == 1
    owner = next(o for o in outcomes if o.status != "copied")
    assert owner.warnings == (sr.WARNING,)
    original = parse_srt(transcript().decode())
    changed = parse_srt(Path(owner.output_path).read_text(encoding="utf8"))
    validate_same_timing(original, changed)
    assert [b.text[0] for b in changed[1:4]] == PARTS
    assert original[0] == changed[0] and original[-1] == changed[-1]
    if mode == "full":
        assert len(forwarded) == 2 and PARTS[0].encode() in forwarded[0]
        assert result["intermediate_cleanup"][owner.track_id]["status"] == "completed"
    assert reconcile_run(store.run_dir, store.run_id, plan.plan_hash)["complete"]
    assert len(resume_provenance(store.run_dir, store.run_id, plan.plan_hash)) == 2
    receipt = read_json(store.run_dir / "receipts" / (owner.track_id + ".json"))
    path = safe_ref(store.run_dir, receipt["stereo_rescue"]["ref"])
    audit = read_json(path)
    assert audit["raw"].encode() == transcript()
    assert PARTS[0].encode() not in (store.run_dir / "events.jsonl").read_bytes()
    with pytest.raises(ProtocolError):
        _verify_rescue(store.run_dir, dict(receipt, warnings=[]))
    audit["evidence"][0]["side"] = "L"
    atomic_json(path, audit)
    with pytest.raises(ProtocolError):
        _verify_rescue(store.run_dir, receipt)
    with pytest.raises(ProtocolError):
        reconcile_run(store.run_dir, store.run_id, plan.plan_hash)


def test_no_previous_context_never_replaces_but_drops_confirmed_silence(tmp_path):
    raw = transcript().replace("静かに。".encode(), "…".encode())
    audio = tmp_path / "clip.wav"
    sf.write(audio, np.tile([.1, -.1], (16000 * 16, 1)), 16000)

    # Even if a channel produces words, missing previous context only yields 2 runs
    # (no independent second prompt), so it must never replace nor drop plausible speech.
    def speech_infer(clip, **kwargs):
        pad = 1 if len(clip) == 8 * 16000 else 5
        words = [SimpleNamespace(start=x - 5 + pad, end=y - 5 + pad, word=t, probability=p)
                 for x, y, t, p in WORDS] if clip.mean() < 0 else []
        return [SimpleNamespace(words=words)], None

    assert sr.rescue_stereo(raw, audio, SimpleNamespace(transcribe=speech_infer), lambda: None) is None

    # Confirmed non-speech (empty decode on both channels) IS dropped safely.
    silent_model = SimpleNamespace(transcribe=lambda clip, **kwargs: ([], None))
    candidate, evidence = sr.rescue_stereo(raw, audio, silent_model, lambda: None)
    assert evidence[0]["action"] == "drop" and evidence[0]["side"] is None
    kept = parse_srt(candidate.decode("utf8"))
    assert [b.index for b in kept] == ["1", "2"]
    assert [b.text[0] for b in kept] == ["…", "なで、なで、なで。"]
    assert sr.replay_rescue(raw, evidence) == candidate


@pytest.mark.parametrize("action", ["cancel", "changed", "tmp", "translation_failed"])
def test_interruption_and_ownership(tmp_path, monkeypatch, action):
    plan, store = prepare(tmp_path)
    task = plan.tracks[0].task
    target = task.transcribe_srt_path
    tmp = target.with_name(target.name + ".tmp")
    token = CancellationToken()

    def decode(*args):
        if action == "cancel":
            token.cancel()
        if action == "changed":
            target.write_bytes(b"external change")
        if action == "tmp":
            tmp.write_bytes(b"external tmp")
        return votes()

    def translate(*args, **kwargs):
        assert action == "translation_failed"
        raise RuntimeError("backend failed")

    monkeypatch.setattr(sr, "_decode", decode)
    outcomes = run_plan(plan, project_root=tmp_path, transcriber=FakeNative(project_root=tmp_path),
                        translator=translate, opencc_converter=None, observer=store.observer,
                        cancel_token=token, rescue_store=store.record_rescue,
                        intermediate_store=store.intermediate_cleanup.capture)
    store.finish(outcomes)
    assert outcomes[0].status == ("cancelled" if action == "cancel" else "failed")
    if action == "translation_failed":
        assert sr.WARNING in outcomes[0].warnings
        assert PARTS[0].encode() in target.read_bytes()
    else:
        assert sr.WARNING not in outcomes[0].warnings
        assert target.read_bytes() == (b"external change" if action == "changed" else transcript())
    if action == "tmp":
        assert tmp.read_bytes() == b"external tmp"
    else:
        assert not tmp.exists()


@pytest.mark.parametrize("action", ["resume", "delete", "alter", "unlink", "receipt"])
def test_rescue_checkpoint_recovery(tmp_path, monkeypatch, action):
    import io
    from uuid import uuid4
    from scripts.asmr_transcribe_lib.gui_plan import build_execution_plan
    from scripts.asmr_transcribe_lib.gui_plan_io import save_plan, load_plan
    from scripts.asmr_transcribe_lib.gui_results import RunStore

    root = tmp_path / "library"
    root.mkdir()
    (root / "voice.wav").write_bytes(b"audio")
    monkeypatch.setattr(sr, "_decode", lambda *args: votes())

    def start(plan):
        run_id = str(uuid4())
        directory = tmp_path / "runs" / run_id
        path = directory / "plan.json"
        frozen = load_plan(path, save_plan(plan, path))
        store = RunStore(directory, run_id, frozen, io.StringIO(), ownership_check=lambda: None)
        store.start()
        return store

    mode = "transcribe_only" if action == "receipt" else "full"
    store = start(build_execution_plan(root, mode=mode))
    token = CancellationToken()

    def interrupt(source, target):
        token.cancel()
        token.checkpoint()

    def observe(event):
        if event.status != "cancelled":
            store.observer(event)

    run_plan(store.plan, project_root=tmp_path, transcriber=FakeNative(project_root=tmp_path),
             translator=interrupt if mode == "full" else None, opencc_converter=None,
             observer=observe, cancel_token=token,
             rescue_store=store.record_rescue, intermediate_store=store.intermediate_cleanup.capture)
    tid = store.plan.tracks[0].track_id
    path = store.run_dir / "asr_checkpoints.json"
    doc = read_json(path)
    checkpoint = doc["checkpoints"][tid]
    audit = safe_ref(store.run_dir, checkpoint["stereo_rescue"]["ref"])
    assert (store.run_dir / "receipts" / (tid + ".json")).exists() == (action == "receipt")
    if action == "receipt":
        path.unlink()
    elif action != "resume":
        if action == "delete":
            audit.unlink()
        elif action == "alter":
            atomic_json(audit, dict(read_json(audit), raw="changed"))
        else:
            del checkpoint["stereo_rescue"]
            atomic_json(path, doc)
        with pytest.raises(ProtocolError):
            resume_provenance(store.run_dir, store.run_id, store.plan.plan_hash)
        return

    proofs = resume_provenance(store.run_dir, store.run_id, store.plan.plan_hash)
    resumed = start(build_execution_plan(root, mode=mode, provenance=proofs))
    assert resumed.plan.tracks[0].rescue_origin

    def copy(source, target):
        target.write_bytes(source.read_bytes())
        return target

    outcomes = run_plan(resumed.plan, project_root=tmp_path, transcriber=lambda **kw: pytest.fail("ASR"),
                        translator=copy if mode == "full" else None, opencc_converter=copy, observer=resumed.observer,
                        rescue_store=resumed.record_rescue, intermediate_store=resumed.intermediate_cleanup.capture)
    assert resumed.finish(outcomes)["outcome"] == "completed"
    audit.unlink()
    receipt = read_json(resumed.run_dir / "receipts" / (tid + ".json"))
    assert sr.WARNING in receipt["warnings"]
    assert reconcile_run(resumed.run_dir, resumed.run_id, resumed.plan.plan_hash)["complete"]


def test_per_channel_veto_and_centered_stereo_and_mono(tmp_path):
    # Per-channel veto: L reproduces credit hallucination while R cleanly rescues real whisper.
    credit = "ご視聴ありがとうございました。"
    raw_credit = transcript(credit, count=1)
    single_span = [(5, 7)]
    r_word = [[5.1, 6.8, "もっと固く", .95]]
    trials_credit = [
        [[[5.0, 6.5, credit, .9]] for _ in range(4)],
        [deepcopy(r_word) for _ in range(4)],
    ]
    assert sr._select(trials_credit, single_span, sr._key(credit), DEFAULT_ASMR_INITIAL_PROMPT) == ("R", ["もっと固く"])

    # Centered stereo: both L and R agree on identical speech -> accept as "LR".
    both_same = [deepcopy(votes()[1]), deepcopy(votes()[1])]
    assert sr._select(both_same, SPANS, sr._key(PHRASE), DEFAULT_ASMR_INITIAL_PROMPT) == ("LR", PARTS)

    # Mono 1-channel audio rescues cleanly as "M".
    mono_audio = tmp_path / "mono.wav"
    sf.write(mono_audio, np.full(16000 * 16, 0.1, dtype="float32"), 16000)

    def mono_infer(clip, **kwargs):
        pad = 1 if len(clip) == 8 * 16000 else 5
        words = [SimpleNamespace(start=x - 5 + pad, end=y - 5 + pad, word=t, probability=p)
                 for x, y, t, p in WORDS]
        return [SimpleNamespace(words=words)], None

    raw = transcript()
    candidate, evidence = sr.rescue_stereo(raw, mono_audio, SimpleNamespace(transcribe=mono_infer), lambda: None)
    assert evidence[0]["action"] == "replace" and evidence[0]["side"] == "M"
    assert [b.text[0] for b in parse_srt(candidate.decode("utf8"))[1:4]] == PARTS
    assert sr.replay_rescue(raw, evidence) == candidate


def test_single_and_partial_prompt_with_adaptive_pad_fallback(tmp_path):
    # Partial prompt leak (like real RJ01489129_0#10 / RJ01489129#89) triggers target detection.
    partial = "サキュバスや魔法少女が耳かき、舌吹き。"
    raw = transcript(partial, count=1)
    assert sr.has_stereo_target(parse_srt(raw.decode("utf8")), DEFAULT_ASMR_INITIAL_PROMPT)

    audio = tmp_path / "short.wav"
    sf.write(audio, np.tile([.1, -.1], (16000 * 16, 1)), 16000)
    seen_lengths = []

    def infer(clip, **kwargs):
        seen_lengths.append(len(clip))
        # pad=5 (12s clip) simulates sigh repetition loop; pad=1 (4s), 0.5 (3s), 1.5 (5s) decode cleanly.
        if len(clip) >= 10 * 16000:
            words = [SimpleNamespace(start=5.1, end=6.8, word="ぃぃぃぃぃぃ", probability=.8)]
            return [SimpleNamespace(words=words)], None
        pad = (len(clip) / 16000 - 2.0) / 2.0
        words = [SimpleNamespace(start=0.1 + pad, end=1.8 + pad, word="大きかったか？", probability=.94)]
        return [SimpleNamespace(words=words)], None

    candidate, evidence = sr.rescue_stereo(raw, audio, SimpleNamespace(transcribe=infer), lambda: None)
    assert evidence[0]["action"] == "replace" and evidence[0]["side"] == "LR"
    assert parse_srt(candidate.decode("utf8"))[1].text == ("大きかったか？",)
    assert any(length == 3 * 16000 for length in seen_lengths)
    assert sr.replay_rescue(raw, evidence) == candidate


def test_drop_hallucination_protects_plausible_speech_and_nonempty_srt(tmp_path):
    credit = "ご視聴ありがとうございました。"
    raw = transcript(credit, count=1)
    single_span = [(5, 7)]

    # 1-char disagreement across votes is plausible real speech -> MUST NOT drop.
    plausible = [
        [[[5.1, 6.8, "ンデル様", .95]], [[5.1, 6.8, "メンデル様。", .95]],
         [[5.1, 6.8, "ンデル様", .95]], [[5.1, 6.8, "メンデル様。", .95]]],
        [[], [], [], []],
    ]
    assert sr._select(plausible, single_span, sr._key(credit), DEFAULT_ASMR_INITIAL_PROMPT) is None
    assert not sr._can_drop(plausible, single_span, sr._key(credit), DEFAULT_ASMR_INITIAL_PROMPT)

    # All-reproduced credit hallucination -> confirmed non-speech -> safe to drop.
    vetoed = [[[[5.0, 6.5, credit, .9]] for _ in range(4)] for _ in range(2)]
    assert sr._can_drop(vetoed, single_span, sr._key(credit), DEFAULT_ASMR_INITIAL_PROMPT)
    evidence = [{"first": 2, "action": "drop", "side": None, "trials": vetoed}]
    candidate = sr.replay_rescue(raw, evidence)
    kept = parse_srt(candidate.decode("utf8"))
    assert [(b.index, b.timestamp, b.text[0]) for b in kept] == [
        ("1", "00:00:03,000 --> 00:00:05,000", "静かに。"),
        ("2", "00:00:07,000 --> 00:00:09,000", "なで、なで、なで。"),
    ]
    # Tampered drop claiming plausible speech must be rejected on replay.
    with pytest.raises(ValueError):
        sr.replay_rescue(raw, [{"first": 2, "action": "drop", "side": None, "trials": plausible}])

    # Never drop every cue in an all-hallucination SRT (empty SRT fails downstream validate_srt).
    only_credit = f"1\n00:00:05,000 --> 00:00:07,000\n{credit}\n".encode()
    audio = tmp_path / "only_credit.wav"
    sf.write(audio, np.zeros((16000 * 16, 2), dtype="float32"), 16000)
    silent_model = SimpleNamespace(transcribe=lambda clip, **kwargs: ([], None))
    assert sr.rescue_stereo(only_credit, audio, silent_model, lambda: None) is None


def test_v1_audit_backwards_compatibility():
    raw = transcript()
    v1_evidence = [{"first": 2, "side": "R", "trials": votes()}]
    replayed = sr.replay_rescue(raw, v1_evidence, policy=sr.POLICY_V1)
    assert [b.text[0] for b in parse_srt(replayed.decode("utf8"))[1:4]] == PARTS
    with pytest.raises(ValueError):
        sr.replay_rescue(raw, [{"first": 2, "action": "drop", "side": None, "trials": votes()}], policy=sr.POLICY_V1)


def test_worker_publish_drop_audit_and_tamper_detection(tmp_path, monkeypatch):
    credit = "ご視聴ありがとうございました。"
    raw_credit = transcript(credit, count=1)

    class CreditNative(PersistentNativeTranscriber):
        def __call__(self, *, transcribe_srt_path, **kwargs):
            Path(transcribe_srt_path).write_bytes(raw_credit)
            return transcribe_srt_path

    plan, store = prepare(tmp_path, mode="full", names=("work/bb.wav",))
    vetoed = [[[[5.0, 6.5, credit, .9]] for _ in range(4)] for _ in range(2)]
    monkeypatch.setattr(sr, "_decode", lambda *args, **kwargs: vetoed)
    seen = []

    def copy_stage(src, dest):
        seen.append(Path(src).read_bytes())
        dest.write_bytes(seen[-1])
        return dest

    outcomes = run_plan(plan, project_root=tmp_path, transcriber=CreditNative(project_root=tmp_path),
                        translator=copy_stage, opencc_converter=copy_stage,
                        observer=store.observer, rescue_store=store.record_rescue,
                        intermediate_store=store.intermediate_cleanup.capture)
    result = store.finish(outcomes)
    assert result["outcome"] == "completed"
    owner = outcomes[0]
    assert owner.warnings == (sr.WARNING,)
    final_blocks = parse_srt(Path(owner.output_path).read_text(encoding="utf8"))
    assert [(b.index, b.text[0]) for b in final_blocks] == [("1", "静かに。"), ("2", "なで、なで、なで。")]
    assert credit.encode() not in seen[0]
    assert reconcile_run(store.run_dir, store.run_id, plan.plan_hash)["complete"]
    receipt = read_json(store.run_dir / "receipts" / (owner.track_id + ".json"))
    audit_path = safe_ref(store.run_dir, receipt["stereo_rescue"]["ref"])
    audit = read_json(audit_path)
    assert audit["policy"] == sr.POLICY and audit["evidence"][0]["action"] == "drop"
    audit["evidence"][0]["action"] = "replace"
    atomic_json(audit_path, audit)
    with pytest.raises(ProtocolError):
        _verify_rescue(store.run_dir, receipt)


def test_codex_findings_drop_protections_and_v1_frozen_filter():
    # Codex P1 #1: 3 clean runs + 1 reproduced run on the same channel must NOT be dropped.
    mixed = [
        [[], [], [], []],
        [deepcopy(WORDS), deepcopy(WORDS), deepcopy(WORDS), [[5.0, 6.5, PHRASE, .9]]],
    ]
    assert sr._select(mixed, SPANS, sr._key(PHRASE), DEFAULT_ASMR_INITIAL_PROMPT) is None
    assert not sr._can_drop(mixed, SPANS, sr._key(PHRASE), DEFAULT_ASMR_INITIAL_PROMPT)

    # Codex P1 #2: short/partial real speech (<55% duration coverage) rejected by _split must NOT be dropped.
    single_span = [(5.0, 7.0)]
    partial_speech = [
        [[], [], [], []],
        [[[5.1, 5.6, "窓を開けて。", .95]] for _ in range(4)],
    ]
    assert sr._split(partial_speech[1][0], single_span) is None
    assert sr._select(partial_speech, single_span, sr._key(PHRASE), DEFAULT_ASMR_INITIAL_PROMPT) is None
    assert not sr._can_drop(partial_speech, single_span, sr._key(PHRASE), DEFAULT_ASMR_INITIAL_PROMPT)

    # Codex P2: historical v1 replay must keep v1 exclusion filter frozen (allows チャンネル登録).
    v1_parts = ["チャンネル登録", "して", "みよう。"]
    v1_words = [[a, b - .1, t, .95] for (a, b), t in zip(SPANS, v1_parts)]
    v1_runs = [[[], [], [], []], [deepcopy(v1_words) for _ in range(4)]]
    raw = transcript()
    v1_ev = [{"first": 2, "side": "R", "trials": v1_runs}]
    replayed = sr.replay_rescue(raw, v1_ev, policy=sr.POLICY_V1)
    assert [b.text[0] for b in parse_srt(replayed.decode("utf8"))[1:4]] == v1_parts
    # While v2 filters チャンネル登録 out of replacement candidates.
    assert sr._select(v1_runs, SPANS, sr._key(PHRASE), DEFAULT_ASMR_INITIAL_PROMPT, policy=sr.POLICY) is None


def test_stage1_screen_drop_and_tamper_verification():
    credit = "ご視聴ありがとうございました。"
    raw = transcript(credit, count=1)

    # Valid Stage-1 non-speech screen (reproduced credit, Whisper silence, or pure repeat loop) drops cleanly.
    screen_nonspeech = [[credit, 0.85, -0.35, 0.86], ["う" * 32, 0.65, -0.25, 6.86]]
    ev = [{"first": 2, "action": "drop", "side": None, "screen": screen_nonspeech}]
    candidate = sr.replay_rescue(raw, ev)
    kept = parse_srt(candidate.decode("utf8"))
    assert [(b.index, b.text[0]) for b in kept] == [("1", "静かに。"), ("2", "なで、なで、なで。")]

    # Stage-1 screen showing confident decoded speech MUST reject drop on replay,
    # even when no_speech_prob is high (>= 0.6) so long as avg_logprob >= -1.0.
    screen_speech = [[credit, 0.85, -0.35, 0.86], ["もっと固く", 0.12, -0.45, 0.89]]
    with pytest.raises(ValueError):
        sr.replay_rescue(raw, [{"first": 2, "action": "drop", "side": None, "screen": screen_speech}])
    screen_high_nsp_speech = [["窓を開けて。", 0.61, -0.35, 0.8], ["", 0.99, -5.0, 0.0]]
    with pytest.raises(ValueError):
        sr.replay_rescue(raw, [{"first": 2, "action": "drop", "side": None, "screen": screen_high_nsp_speech}])
    # Mixed screen containing clean dialogue alongside the hallucination MUST escalate, never drop,
    # even when repeated hallucinations push compression ratio above 2.4 or fuzzy-match a prompt leak.
    screen_mixed = [[f"窓を開けて。{credit}", 0.01, -0.2, 0.95], ["", 0.99, -5.0, 0.0]]
    with pytest.raises(ValueError):
        sr.replay_rescue(raw, [{"first": 2, "action": "drop", "side": None, "screen": screen_mixed}])
    screen_high_cr_mixed = [[f"窓を開けて。{credit * 4}", 0.01, -0.2, 2.91], ["", 0.99, -5.0, 0.0]]
    with pytest.raises(ValueError):
        sr.replay_rescue(raw, [{"first": 2, "action": "drop", "side": None, "screen": screen_high_cr_mixed}])
    prompt_sentence = DEFAULT_ASMR_INITIAL_PROMPT.split("。")[0] + "。"
    screen_short_dialogue_plus_prompt = [[f"待って。{prompt_sentence}", 0.01, -0.2, 0.9], ["", 0.99, -5.0, 0.0]]
    with pytest.raises(ValueError):
        sr.replay_rescue(raw, [{"first": 2, "action": "drop", "side": None, "screen": screen_short_dialogue_plus_prompt}])

    # Padded reproduction outside the target interval AND mixed in-target dialogue+hallucination
    # must NOT suppress protection for recovered dialogue.
    single_span = [(5.0, 7.0)]
    padded_outer_repro = [
        [[], [], [], []],
        [[[5.1, 5.6, "窓を開けて。", 0.95], [7.1, 7.6, credit, 0.9]] for _ in range(4)],
    ]
    assert not sr._can_drop(padded_outer_repro, single_span, sr._key(credit), DEFAULT_ASMR_INITIAL_PROMPT)
    with pytest.raises(ValueError):
        sr.replay_rescue(raw, [{"first": 2, "action": "drop", "side": None, "trials": padded_outer_repro}])
    mixed_in_target = [
        [[], [], [], []],
        [[[5.1, 5.6, "窓を開けて。", 0.95], [5.7, 6.8, credit, 0.2]] for _ in range(4)],
    ]
    assert not sr._can_drop(mixed_in_target, single_span, sr._key(credit), DEFAULT_ASMR_INITIAL_PROMPT)
    with pytest.raises(ValueError):
        sr.replay_rescue(raw, [{"first": 2, "action": "drop", "side": None, "trials": mixed_in_target}])
    short_dialogue_plus_prompt = [
        [[], [], [], []],
        [[[5.1, 5.6, "待って。", 0.95], [5.7, 6.8, prompt_sentence, 0.2]] for _ in range(4)],
    ]
    assert not sr._can_drop(short_dialogue_plus_prompt, single_span, sr._key(credit), DEFAULT_ASMR_INITIAL_PROMPT)
    with pytest.raises(ValueError):
        sr.replay_rescue(raw, [{"first": 2, "action": "drop", "side": None, "trials": short_dialogue_plus_prompt}])

    # When the original cue ITSELF is a fuzzy-matched prompt leak with short embedded dialogue
    # (e.g. "待って。日本語の成人向けASMR音声作品です。"), both screen and Stage-2 drop checks
    # must preserve the embedded dialogue rather than masking the whole original string.
    fuzzy_orig = f"待って。{prompt_sentence}"
    raw_fuzzy = transcript(fuzzy_orig, count=1)
    assert sr.has_stereo_target(parse_srt(raw_fuzzy.decode("utf8")), DEFAULT_ASMR_INITIAL_PROMPT)
    with pytest.raises(ValueError):
        sr.replay_rescue(raw_fuzzy, [{"first": 2, "action": "drop", "side": None,
                                      "screen": [[fuzzy_orig, 0.01, -0.2, 0.9], ["", 0.99, -5.0, 0.0]]}])
    assert not sr._can_drop(short_dialogue_plus_prompt, single_span, sr._key(fuzzy_orig), DEFAULT_ASMR_INITIAL_PROMPT)
    with pytest.raises(ValueError):
        sr.replay_rescue(raw_fuzzy, [{"first": 2, "action": "drop", "side": None,
                                      "trials": short_dialogue_plus_prompt}])

    # Non-finite values (NaN / Inf) or positive avg_logprob in screen must be rejected.
    with pytest.raises(ValueError):
        sr.replay_rescue(raw, [{"first": 2, "action": "drop", "side": None, "screen": [["", float("nan"), -1.0, 0.0]]}])
    with pytest.raises(ValueError):
        sr.replay_rescue(raw, [{"first": 2, "action": "drop", "side": None, "screen": [["", 0.9, -1.2, float("inf")]]}])
    with pytest.raises(ValueError):
        sr.replay_rescue(raw, [{"first": 2, "action": "drop", "side": None, "screen": [["", 0.9, 0.5, 0.0]]}])

    # Stage-2 replace backed by Stage-1 screen verifies explicitly skipped channels were non-speech,
    # while allowing an escalated channel (not in skipped) that legitimately decoded to empty runs.
    raw3 = transcript()
    good_screen = [["おーおーおーおー", 0.72, -1.15, 1.41], ["窓から見える星だね。", 0.08, -0.25, 0.95]]
    ok_ev = [{"first": 2, "action": "replace", "side": "R", "trials": votes(), "screen": good_screen, "skipped": [0]}]
    assert [b.text[0] for b in parse_srt(sr.replay_rescue(raw3, ok_ev).decode("utf8"))[1:4]] == PARTS

    # Both channels escalated (skipped=[]); L legitimately returned empty runs in Stage 2 -> valid replace!
    both_esc_screen = [["別の台詞だよ。", 0.05, -0.25, 0.9], ["窓から見える星だね。", 0.08, -0.25, 0.95]]
    both_esc_ev = [{"first": 2, "action": "replace", "side": "R", "trials": votes(), "screen": both_esc_screen, "skipped": []}]
    assert [b.text[0] for b in parse_srt(sr.replay_rescue(raw3, both_esc_ev).decode("utf8"))[1:4]] == PARTS

    # Explicitly claiming skipped=[0] when Stage-1 screen[0] showed plausible speech MUST fail replay.
    with pytest.raises(ValueError):
        sr.replay_rescue(raw3, [{"first": 2, "action": "replace", "side": "R", "trials": votes(),
                                 "screen": both_esc_screen, "skipped": [0]}])
    # Claiming skipped=[0] without screen evidence MUST fail replay.
    with pytest.raises(ValueError):
        sr.replay_rescue(raw3, [{"first": 2, "action": "replace", "side": "R", "trials": votes(), "skipped": [0]}])
