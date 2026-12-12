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
    ("なで、なで、なで。", 6), ("元気になれ。", 4), (PHRASE, 2),
    ("大事な声。" + PHRASE, 3), ("よいしょ。", 5), ("どうして？", 3),
])
def test_non_targets_never_decode(phrase, count, monkeypatch):
    monkeypatch.setattr(sr, "_decode", lambda *args: pytest.fail("unexpected retry"))
    assert sr.rescue_stereo(transcript(phrase, count), None, None, lambda: None) is None


@pytest.mark.parametrize("case", ["silent", "conflict", "real", "low", "late", "empty",
                                 "disagree", "loop", "injection", "missing_vote"])
def test_do_not_replace_on_uncertainty(case):
    runs = votes()
    if case == "silent":
        runs[1] = runs[0]
    elif case == "conflict":
        runs[0] = deepcopy(runs[1])
    elif case == "real":
        runs[0][1] = [[5, 6, PHRASE, .9]]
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
    assert evidence[0]["side"] == "R"
    assert sr.replay_rescue(raw, evidence) == candidate
    token = CancellationToken()
    token.cancel()
    with pytest.raises(PipelineCancelled):
        sr.rescue_stereo(raw, audio, model, token.checkpoint)
    sf.write(audio, np.zeros(16000*16), 16000)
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


def test_no_previous_context_is_not_two_independent_votes(monkeypatch):
    raw = transcript().replace("静かに。".encode(), "…".encode())
    monkeypatch.setattr(sr, "_decode", lambda *args: pytest.fail("missing context"))
    assert sr.rescue_stereo(raw, None, None, lambda: None) is None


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
