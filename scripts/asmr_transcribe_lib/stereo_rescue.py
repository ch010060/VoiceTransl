"""Bounded GUI-only retry and hallucination cleanup for prompt leaks and credit outros."""
from __future__ import annotations

from dataclasses import replace
from difflib import SequenceMatcher
from math import gcd
import re
from statistics import median

from .srt_normalization import _milliseconds
from .srt_utils import format_srt, parse_srt, validate_same_timing

WARNING = "ASR_STEREO_RESCUED"
POLICY_V1 = "stereo-consensus-v1"
POLICY = "stereo-consensus-v2"
SUPPORTED_POLICIES = frozenset({POLICY_V1, POLICY})
RATE = 16000
MAX_GROUPS_V1 = 3
MAX_GROUPS = 12
_KANA = str.maketrans({i: i - 96 for i in range(0x30A1, 0x30F7)})
_CREDIT_RE = re.compile(
    r"^(?:(?:最後|本日|今回)(?:まで|も))?ご視聴(?:本当に|誠に)?ありがとうございまし?た$"
    r"|^ちゃんねる登録(?:と高評価)?を?(?:よろしく)?お願いします$"
)
_HALLUC_RE = re.compile(r"ご視聴|おやすみ|お疲れ|ありがとうございました|ちゃんねる登録|(.{1,6})\1{2}")


def _key(text):
    return re.sub(r"[\W_]+", "", text).translate(_KANA)


def _is_prompt_leak(key, prompt_key):
    if len(key) < 8:
        return False
    if key in prompt_key:
        return True
    blocks = SequenceMatcher(None, key, prompt_key, autojunk=False).get_matching_blocks()
    longest = max((b.size for b in blocks), default=0)
    matched = sum(b.size for b in blocks if b.size >= 2)
    return longest >= 10 and matched >= 12 and len(key) - matched <= 3


def _is_credit(key):
    return bool(_CREDIT_RE.match(key))


def _is_hallucination_text(key, prompt_key):
    if _HALLUC_RE.search(key):
        return True
    return any(key[i:i + 8] in prompt_key for i in range(max(0, len(key) - 7)))


def _groups(blocks, prompt, *, policy=POLICY):
    prompt_key = _key(prompt)
    phrases = {_key(s) for s in prompt.split("。") if len(_key(s)) >= 8}
    times = [tuple(_milliseconds(t) / 1000 for t in b.timestamp.split(" --> ")) for b in blocks]
    texts = [_key("".join(b.text)) for b in blocks]
    i = 0
    while i < len(blocks):
        j = i + 1
        while (j < len(blocks) and texts[j] == texts[i]
               and 0 <= times[j][0] - times[j - 1][1] <= 1):
            j += 1
        if policy == POLICY_V1:
            matched = texts[i] in phrases and j - i >= 3
            kind = "prompt"
        else:
            if _is_prompt_leak(texts[i], prompt_key):
                matched, kind = True, "prompt"
            elif _is_credit(texts[i]):
                matched, kind = True, "credit"
            else:
                matched, kind = False, None
        if (matched and times[j - 1][1] - times[i][0] <= 18
                and all(a < b for a, b in times[i:j])
                and (not i or times[i - 1][1] <= times[i][0])
                and (j == len(blocks) or times[j][0] >= times[j - 1][1])):
            yield i, times[i:j], kind
        i = j


def has_stereo_target(blocks, prompt):
    return next(_groups(blocks, prompt), None) is not None


def _split(words, spans):
    start, end = spans[0][0], spans[-1][1]
    words = [(x, y, t, p) for x, y, t, p in words if start <= x < end and _key(t)]
    if (not words or words[-1][1] > end + .35
            or words[-1][1] - words[0][0] < .55 * (end - start)
            or any(not (x <= y and 0 <= p <= 1) or len(t.splitlines()) != 1
                   or '\r' in t or '\n' in t or '-->' in t for x, y, t, p in words)
            or any(l[1] > r[0] for l, r in zip(words, words[1:]))
            or median(w[3] for w in words) < .7):
        return None
    cuts = [0]
    for left, right in zip(spans, spans[1:]):
        boundary = (left[1] + right[0]) / 2
        choices = []
        for idx in range(cuts[-1] + 1, len(words)):
            delta = abs(words[idx][0] - boundary)
            if delta <= .55:
                # Prefer a script transition to cutting a Japanese word in half.
                transition = (re.match("[ァ-ヶ一-龥]", words[idx][2])
                              and not re.search("[ァ-ヶ一-龥]$", words[idx - 1][2]))
                choices.append((delta - (.55 if transition else 0), idx))
        if not choices:
            return None
        cuts.append(min(choices)[1])
    cuts.append(len(words))
    parts = []
    for (a, b), i, j in zip(spans, cuts, cuts[1:]):
        text = "".join(w[2] for w in words[i:j]).strip()
        if len(_key(text)) < 2 or words[i][0] >= b or words[j - 1][1] <= a:
            return None
        parts.append(text)
    return parts


def _valid_word_entry(entry):
    if not isinstance(entry, (list, tuple)) or len(entry) != 4:
        return False
    x, y, t, p = entry
    return (isinstance(x, (int, float)) and not isinstance(x, bool)
            and isinstance(y, (int, float)) and not isinstance(y, bool)
            and isinstance(t, str)
            and isinstance(p, (int, float)) and not isinstance(p, bool)
            and x <= y and 0 <= p <= 1)


def _best_punctuated(votes):
    return max(votes, key=lambda v: sum(t.count("。") + t.count("、") for t in v))


def _reproduced(runs, original):
    return any(original in _key("".join(w[2] for w in run)) for run in runs)


def _select(trials, spans, original, prompt, *, policy=POLICY):
    prompt_key = _key(prompt)
    if policy == POLICY_V1:
        if len(trials) != 2 or any(len(side) != 4 for side in trials):
            return None
        options = []
        for side, runs in zip("LR", trials):
            # A single reproduction of the original is enough to veto the edit in v1.
            if _reproduced(runs, original):
                return None
            votes = [_split(run, spans) for run in runs]
            if not all(votes) or len({tuple(map(_key, vote)) for vote in votes}) != 1:
                continue
            text = _key("".join(votes[0]))
            if _is_hallucination_text(text, prompt_key):
                continue
            options.append((side, _best_punctuated(votes)))
        return options[0] if len(options) == 1 else None

    if len(trials) not in (1, 2) or any(len(side) != 4 for side in trials):
        return None
    sides = ("M",) if len(trials) == 1 else ("L", "R")
    options = []
    for side, runs in zip(sides, trials):
        # Per-channel veto: an SFX-masked ear reproducing the hallucination does not veto a clean ear.
        if _reproduced(runs, original):
            continue
        votes = [_split(run, spans) for run in runs]
        if not all(votes) or len({tuple(map(_key, vote)) for vote in votes}) != 1:
            continue
        text = _key("".join(votes[0]))
        if _is_hallucination_text(text, prompt_key):
            continue
        options.append((side, _best_punctuated(votes)))
    if len(options) == 1:
        return options[0]
    if len(options) == 2 and tuple(map(_key, options[0][1])) == tuple(map(_key, options[1][1])):
        return ("LR", _best_punctuated([options[0][1], options[1][1]]))
    return None


def _can_drop(trials, spans, original, prompt):
    if (not isinstance(trials, (list, tuple)) or len(trials) not in (1, 2)
            or any(not isinstance(runs, (list, tuple)) or len(runs) not in (2, 4) for runs in trials)):
        return False
    for runs in trials:
        for run in runs:
            if not isinstance(run, (list, tuple)) or any(not _valid_word_entry(w) for w in run):
                return False
    if _select(trials, spans, original, prompt, policy=POLICY) is not None:
        return False
    prompt_key = _key(prompt)
    for runs in trials:
        if _reproduced(runs, original):
            continue
        clean_votes = 0
        for run in runs:
            vote = _split(run, spans)
            if vote and not _is_hallucination_text(_key("".join(vote)), prompt_key):
                clean_votes += 1
        # Keep any segment where a channel shows plausible real speech despite imperfect consensus.
        if (len(runs) == 4 and clean_votes >= 2) or (len(runs) == 2 and clean_votes >= 1):
            return False
    return True


def _decode(audio, spans, previous, model, checkpoint, *, pads=(1, 5)):
    import soundfile as sf
    from scipy.signal import resample_poly

    a, b = spans[0][0], spans[-1][1]
    max_pad = max(pads)
    left = max(0, a - max_pad)
    try:
        info = sf.info(audio)
        if info.channels not in (1, 2) or not 8000 <= info.samplerate <= 192000 or b > info.duration:
            return None
        sr = info.samplerate
        wave, _ = sf.read(audio, start=round(left * sr), stop=round((b + max_pad) * sr),
                          always_2d=True, dtype="float32")
    except (OSError, RuntimeError, ValueError, TypeError):
        return None
    if wave.shape[1] not in (1, 2) or len(wave) < round((b - left) * sr):
        return None
    data = resample_poly(wave, RATE // gcd(sr, RATE), sr // gcd(sr, RATE), axis=0)
    prompts = (None, previous) if _key(previous) else (None,)
    trials = []
    for channel in data.T:
        runs = []
        for pad in pads:
            off = max(0, a - pad)
            clip = channel[round((off - left) * RATE):round((b + pad - left) * RATE)].copy()
            for prompt in prompts:
                checkpoint()
                segments, _ = model.transcribe(
                    clip, language="ja", beam_size=5, temperature=0., vad_filter=False,
                    word_timestamps=True, initial_prompt=prompt,
                    condition_on_previous_text=False, max_new_tokens=160)
                runs.append([[round(off + w.start, 3), round(off + w.end, 3), w.word,
                              round(w.probability, 4)] for s in segments for w in s.words or []])
                checkpoint()
        trials.append(runs)
    return trials


def _validate_subset_timing(original, candidate, dropped_indices):
    expected = [b for idx, b in enumerate(original) if idx not in dropped_indices]
    if not expected:
        raise ValueError("cannot drop every subtitle block")
    if len(expected) != len(candidate):
        raise ValueError(f"subtitle block count mismatch: {len(expected)} expected vs {len(candidate)} candidate")
    for pos, (left, right) in enumerate(zip(expected, candidate, strict=True), start=1):
        if right.index != str(pos):
            raise ValueError(f"subtitle index not sequential at block {pos}: {right.index!r}")
        if left.timestamp != right.timestamp:
            raise ValueError(f"subtitle timestamp changed at block {pos}: {left.timestamp!r} != {right.timestamp!r}")


def rescue_stereo(raw, audio, model, checkpoint):
    from .cli import DEFAULT_ASMR_INITIAL_PROMPT as prompt

    blocks = parse_srt(raw.decode("utf8"))
    if format_srt(blocks).encode() != raw:
        return None
    evidence = []
    for i, spans, _kind in list(_groups(blocks, prompt))[:MAX_GROUPS]:
        start = spans[0][0]
        previous = "".join("".join(b.text) for b in blocks[:i]
                           if start - 40 < _milliseconds(b.timestamp.split(" --> ")[1]) / 1000 <= start
                           and _key("".join(b.text)) not in _key(prompt)
                           and not re.search("ご視聴|おやすみ", "".join(b.text)))[-80:]
        trials = _decode(audio, spans, previous, model, checkpoint)
        if not trials:
            continue
        orig_key = _key("".join(blocks[i].text))
        selection = _select(trials, spans, orig_key, prompt)
        if selection:
            evidence.append(dict(first=i + 1, action="replace", side=selection[0], trials=trials))
            continue
        # Short single-segment fallback when pad=5 pulls in adjacent non-speech sighs/loops.
        fallback_trials = None
        if (_key(previous) and len(spans) == 1 and spans[0][1] - spans[0][0] <= 6.0
                and not all(_reproduced(runs, orig_key) for runs in trials)):
            fallback_trials = _decode(audio, spans, previous, model, checkpoint, pads=(0.5, 1.5))
            if fallback_trials:
                fb_selection = _select(fallback_trials, spans, orig_key, prompt)
                if fb_selection:
                    evidence.append(dict(first=i + 1, action="replace", side=fb_selection[0], trials=fallback_trials))
                    continue
        if _can_drop(trials, spans, orig_key, prompt) and (
                fallback_trials is None or _can_drop(fallback_trials, spans, orig_key, prompt)):
            evidence.append(dict(first=i + 1, action="drop", side=None, trials=trials))
    if not evidence:
        return None
    # Never drop every subtitle block; an empty SRT fails downstream validation.
    groups_by_first = {i + 1: len(spans) for i, spans, _ in list(_groups(blocks, prompt))[:MAX_GROUPS]}
    dropped_count = sum(groups_by_first[item["first"]] for item in evidence if item["action"] == "drop")
    if dropped_count >= len(blocks):
        evidence = [item for item in evidence if item["action"] != "drop"]
    if evidence:
        return replay_rescue(raw, evidence), evidence
    return None


def replay_rescue(raw, evidence, *, policy=POLICY):
    from .cli import DEFAULT_ASMR_INITIAL_PROMPT as prompt

    if policy not in SUPPORTED_POLICIES:
        raise ValueError(f"unsupported rescue policy: {policy!r}")
    original = parse_srt(raw.decode("utf8"))
    cap = MAX_GROUPS_V1 if policy == POLICY_V1 else MAX_GROUPS
    groups = {i: spans for i, spans, _ in list(_groups(original, prompt, policy=policy))[:cap]}
    if not evidence or format_srt(original).encode() != raw:
        raise ValueError("invalid original rescue evidence")
    replacements: dict[int, str] = {}
    drops: set[int] = set()
    for item in evidence:
        i = item["first"] - 1
        spans = groups.pop(i)
        action = item.get("action", "replace")
        orig_key = _key("".join(original[i].text))
        if policy == POLICY_V1 and action != "replace":
            raise ValueError("v1 rescue policy only supports replace")
        if action == "replace":
            choice = _select(item["trials"], spans, orig_key, prompt, policy=policy)
            if not choice or choice[0] != item["side"]:
                raise ValueError("stereo consensus mismatch")
            for j, text in enumerate(choice[1], i):
                replacements[j] = text
        elif action == "drop":
            if item.get("side") is not None or not _can_drop(item["trials"], spans, orig_key, prompt):
                raise ValueError("hallucination drop mismatch")
            drops.update(range(i, i + len(spans)))
        else:
            raise ValueError(f"unknown rescue action: {action!r}")
    if not drops:
        blocks = [replace(b, text=(replacements[idx],)) if idx in replacements else b
                  for idx, b in enumerate(original)]
        candidate = format_srt(blocks)
        validate_same_timing(original, parse_srt(candidate))
        return candidate.encode()
    kept = []
    for idx, block in enumerate(original):
        if idx in drops:
            continue
        text = (replacements[idx],) if idx in replacements else block.text
        kept.append(replace(block, index=str(len(kept) + 1), text=text))
    if not kept:
        raise ValueError("cannot drop every subtitle block")
    candidate = format_srt(kept)
    _validate_subset_timing(original, parse_srt(candidate), drops)
    return candidate.encode()
