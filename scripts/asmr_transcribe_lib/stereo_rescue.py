"""Bounded GUI-only retry of consecutive copies of a built-in prompt sentence."""
from __future__ import annotations

from dataclasses import replace
from math import gcd
import re
from statistics import median

from .srt_normalization import _milliseconds
from .srt_utils import format_srt, parse_srt, validate_same_timing

WARNING = "ASR_STEREO_RESCUED"
POLICY = "stereo-consensus-v1"
RATE = 16000
_KANA = str.maketrans({i: i - 96 for i in range(0x30A1, 0x30F7)})


def _key(text):
    return re.sub(r"[\W_]+", "", text).translate(_KANA)


def _groups(blocks, prompt):
    # Match whole sentences only. Never search gaps, partial matches or generic loops.
    phrases = {_key(s) for s in prompt.split("。") if len(_key(s)) >= 8}
    times = [tuple(_milliseconds(t) / 1000 for t in b.timestamp.split(" --> ")) for b in blocks]
    texts = [_key("".join(b.text)) for b in blocks]
    i = 0
    while i < len(blocks):
        j = i + 1
        while (j < len(blocks) and texts[j] == texts[i]
               and 0 <= times[j][0] - times[j-1][1] <= 1):
            j += 1
        if (texts[i] in phrases and j - i >= 3 and times[j-1][1] - times[i][0] <= 18
                and all(a < b for a, b in times[i:j])
                and (not i or times[i-1][1] <= times[i][0])
                and (j == len(blocks) or times[j][0] >= times[j-1][1])):
            yield i, times[i:j]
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
                              and not re.search("[ァ-ヶ一-龥]$", words[idx-1][2]))
                choices.append((delta - (.55 if transition else 0), idx))
        if not choices:
            return None
        cuts.append(min(choices)[1])
    cuts.append(len(words))
    parts = []
    for (a, b), i, j in zip(spans, cuts, cuts[1:]):
        text = "".join(w[2] for w in words[i:j]).strip()
        if len(_key(text)) < 2 or words[i][0] >= b or words[j-1][1] <= a:
            return None
        parts.append(text)
    return parts


def _select(trials, spans, original, prompt):
    if len(trials) != 2 or any(len(side) != 4 for side in trials):
        return None
    options = []
    for side, runs in zip("LR", trials):
        # A single reproduction of the original is enough to veto the edit.
        if any(original in _key("".join(w[2] for w in run)) for run in runs):
            return None
        votes = [_split(run, spans) for run in runs]
        if not all(votes) or len({tuple(map(_key, vote)) for vote in votes}) != 1:
            continue
        text = _key("".join(votes[0]))
        if (re.search(r"ご視聴|おやすみ|お疲れ|ありがとうございました|(.{1,6})\1{2}", text)
                or any(text[i:i+8] in _key(prompt) for i in range(len(text)-7))):
            continue
        options.append((side, max(votes, key=lambda v: sum(t.count("。") + t.count("、") for t in v))))
    return options[0] if len(options) == 1 else None


def _decode(audio, spans, previous, model, checkpoint):
    import soundfile as sf
    from scipy.signal import resample_poly

    a, b = spans[0][0], spans[-1][1]
    left = max(0, a - 5)
    try:
        info = sf.info(audio)
        if info.channels != 2 or not 8000 <= info.samplerate <= 192000 or b > info.duration:
            return None
        sr = info.samplerate
        wave, _ = sf.read(audio, start=round(left*sr), stop=round((b+5)*sr),
                          always_2d=True, dtype="float32")
    except (OSError, RuntimeError, ValueError):
        return None
    if wave.shape[1] != 2 or len(wave) < round((b-left)*sr):
        return None
    data = resample_poly(wave, RATE // gcd(sr, RATE), sr // gcd(sr, RATE), axis=0)
    trials = []
    for channel in data.T:
        runs = []
        for pad in (1, 5):
            off = max(0, a-pad)
            clip = channel[round((off-left)*RATE):round((b+pad-left)*RATE)].copy()
            for prompt in (None, previous):
                checkpoint()
                segments, _ = model.transcribe(
                    clip, language="ja", beam_size=5, temperature=0., vad_filter=False,
                    word_timestamps=True, initial_prompt=prompt,
                    condition_on_previous_text=False, max_new_tokens=160)
                runs.append([[round(off+w.start, 3), round(off+w.end, 3), w.word,
                              round(w.probability, 4)] for s in segments for w in s.words or []])
                checkpoint()
        trials.append(runs)
    return trials


def rescue_stereo(raw, audio, model, checkpoint):
    from .cli import DEFAULT_ASMR_INITIAL_PROMPT as prompt

    blocks = parse_srt(raw.decode("utf8"))
    if format_srt(blocks).encode() != raw:
        return None
    evidence = []
    for i, spans in list(_groups(blocks, prompt))[:3]:
        start = spans[0][0]
        previous = "".join("".join(b.text) for b in blocks[:i]
                           if start-40 < _milliseconds(b.timestamp.split(" --> ")[1])/1000 <= start
                           and _key("".join(b.text)) not in _key(prompt)
                           and not re.search("ご視聴|おやすみ", "".join(b.text)))[-80:]
        if not _key(previous):
            continue
        trials = _decode(audio, spans, previous, model, checkpoint)
        if not trials:
            continue
        selection = _select(trials, spans, _key("".join(blocks[i].text)), prompt)
        if selection:
            evidence.append(dict(first=i+1, side=selection[0], trials=trials))
    if evidence:
        return replay_rescue(raw, evidence), evidence
    return None


def replay_rescue(raw, evidence):
    from .cli import DEFAULT_ASMR_INITIAL_PROMPT as prompt

    original = parse_srt(raw.decode("utf8"))
    groups = dict(list(_groups(original, prompt))[:3])
    blocks = original.copy()
    if not evidence or format_srt(original).encode() != raw:
        raise ValueError("invalid original rescue evidence")
    for item in evidence:
        i = item["first"] - 1
        spans = groups.pop(i)
        choice = _select(item["trials"], spans, _key("".join(original[i].text)), prompt)
        if not choice or choice[0] != item["side"]:
            raise ValueError("stereo consensus mismatch")
        for j, text in enumerate(choice[1], i):
            blocks[j] = replace(original[j], text=(text,))
    candidate = format_srt(blocks)
    validate_same_timing(original, parse_srt(candidate))
    return candidate.encode()
