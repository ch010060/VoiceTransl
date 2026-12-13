"""Bounded GUI-only retry and hallucination cleanup for prompt leaks and credit outros."""
from __future__ import annotations

from dataclasses import replace
from difflib import SequenceMatcher
from math import gcd, isfinite
import re
from statistics import median
import zlib

from .srt_normalization import _milliseconds
from .srt_utils import format_srt, parse_srt, validate_same_timing

WARNING = "ASR_STEREO_RESCUED"
POLICY_V1 = "stereo-consensus-v1"
POLICY = "stereo-consensus-v2"
SUPPORTED_POLICIES = frozenset({POLICY_V1, POLICY})
RATE = 16000
MAX_GROUPS_V1 = 3
MAX_GROUPS = 12
_SCREEN_PAD = 0.5
_SCREEN_MAX_TOKENS = 64
_SCREEN_BATCH_SIZE = 12
_SCREEN_NSP_THRESHOLD = 0.6
_SCREEN_LOGPROB_THRESHOLD = -1.0
_KANA = str.maketrans({i: i - 96 for i in range(0x30A1, 0x30F7)})
_CREDIT_RE = re.compile(
    r"^(?:(?:最後|本日|今回)(?:まで|も))?ご視聴(?:本当に|誠に)?ありがとうございまし?た$"
    r"|^ちゃんねる登録(?:と高評価)?を?(?:よろしく)?お願いします$"
)
# Keep v1 exclusion regex frozen so historical v1 receipts remain replayable.
_HALLUC_RE_V1 = re.compile(r"ご視聴|おやすみ|お疲れ|ありがとうございました|(.{1,6})\1{2}")
_HALLUC_RE_V2 = re.compile(r"ご視聴|おやすみ|お疲れ|ありがとうございました|ちゃんねる登録|(.{1,6})\1{2}")
_HALLUC_SPAN_RE = re.compile(
    r"(?:(?:最後|本日|今回)(?:まで|も))?ご視聴(?:本当に|誠に)?ありがとうございまし?た"
    r"|ちゃんねる登録(?:と高評価)?を?(?:よろしく)?お願いします"
    r"|おやすみ(?:なさい)?|お疲れ(?:様(?:でした)?)?|ありがとうございまし?た"
    r"|ご視聴|(.{1,16}?)\1{2,}"
)


def _key(text):
    return re.sub(r"[\W_]+", "", text).translate(_KANA)


def _compression_ratio(text: str) -> float:
    data = text.encode("utf-8")
    return len(data) / len(zlib.compress(data)) if data else 0.0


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


def _is_hallucination_text(key, prompt_key, *, policy=POLICY):
    regex = _HALLUC_RE_V1 if policy == POLICY_V1 else _HALLUC_RE_V2
    if regex.search(key):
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


def _is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _valid_word_entry(entry):
    if not isinstance(entry, (list, tuple)) or len(entry) != 4:
        return False
    x, y, t, p = entry
    return (_is_finite_number(x) and _is_finite_number(y) and isinstance(t, str)
            and _is_finite_number(p) and x <= y and 0 <= p <= 1)


def _valid_screen_entry(entry):
    if not isinstance(entry, (list, tuple)) or len(entry) != 4:
        return False
    text, nsp, avg_lp, cr = entry
    return (isinstance(text, str) and _is_finite_number(nsp)
            and _is_finite_number(avg_lp) and _is_finite_number(cr)
            and 0 <= nsp <= 1 and avg_lp <= 0 and cr >= 0)


def _hallucination_mask(key, prompt_key):
    """Return boolean mask marking only exact hallucination/prompt/repetition spans in `key`."""
    n = len(key)
    mask = [False] * n
    if not n:
        return mask
    for match in _HALLUC_SPAN_RE.finditer(key):
        for idx in range(match.start(), match.end()):
            mask[idx] = True
    for block in SequenceMatcher(None, key, prompt_key, autojunk=False).get_matching_blocks():
        if block.size >= 8:
            for idx in range(block.a, block.a + block.size):
                mask[idx] = True
    return mask


def _residual_non_hallucination(key, prompt_key):
    mask = _hallucination_mask(key, prompt_key)
    return "".join(ch for ch, is_h in zip(key, mask) if not is_h)


def _screen_is_nonspeech(entry, prompt_key):
    text, nsp, avg_lp, _cr = entry
    k = _key(text)
    # Match Whisper's native silence gate (no_speech_prob >= 0.6 AND avg_logprob < -1.0),
    # and require escalation whenever >=2 non-hallucination chars remain (never short-circuit on CR).
    if nsp >= _SCREEN_NSP_THRESHOLD and avg_lp < _SCREEN_LOGPROB_THRESHOLD:
        return True
    return len(_residual_non_hallucination(k, prompt_key)) < 2


def _can_drop_screen(screen, prompt):
    if not isinstance(screen, (list, tuple)) or len(screen) not in (1, 2):
        return False
    if any(not _valid_screen_entry(entry) for entry in screen):
        return False
    prompt_key = _key(prompt)
    return all(_screen_is_nonspeech(entry, prompt_key) for entry in screen)


def _best_punctuated(votes):
    return max(votes, key=lambda v: sum(t.count("。") + t.count("、") for t in v))


def _reproduced(runs, original):
    return any(original in _key("".join(w[2] for w in run)) for run in runs)


def _has_speech_in_run(run, spans, prompt_key):
    """Conservative speech-presence check for drop protection (no coverage/split requirement)."""
    start, end = spans[0][0], spans[-1][1]
    words = [(x, y, t, p) for x, y, t, p in run if x < end and y > start and _key(t)]
    if not words:
        return False
    word_keys = [_key(w[2]) for w in words]
    joined = "".join(word_keys)
    mask = _hallucination_mask(joined, prompt_key)
    residual_len = sum(1 for is_h in mask if not is_h)
    if residual_len < 2:
        return False
    # Evaluate confidence over words contributing non-hallucination characters so a low-prob
    # hallucinated suffix cannot drag down clean dialogue confidence.
    clean_probs = []
    offset = 0
    for wk, w in zip(word_keys, words):
        end_off = offset + len(wk)
        if any(not mask[idx] for idx in range(offset, end_off)):
            clean_probs.append(w[3])
        offset = end_off
    return bool(clean_probs) and median(clean_probs) >= .7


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
            if _is_hallucination_text(text, prompt_key, policy=POLICY_V1):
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
        if _is_hallucination_text(text, prompt_key, policy=POLICY):
            continue
        options.append((side, _best_punctuated(votes)))
    if len(options) == 1:
        return options[0]
    if len(options) == 2 and tuple(map(_key, options[0][1])) == tuple(map(_key, options[1][1])):
        return ("LR", _best_punctuated([options[0][1], options[1][1]]))
    return None


def _valid_trials(trials):
    if (not isinstance(trials, (list, tuple)) or len(trials) not in (1, 2)
            or any(not isinstance(runs, (list, tuple)) or len(runs) not in (2, 4) for runs in trials)):
        return False
    for runs in trials:
        for run in runs:
            if not isinstance(run, (list, tuple)) or any(not _valid_word_entry(w) for w in run):
                return False
    return True


def _screen_matches_skipped_channels(screen, trials, prompt, *, skipped=None):
    if skipped is None:
        skipped_list = []
    elif (not isinstance(skipped, (list, tuple))
          or any(not isinstance(idx, int) or isinstance(idx, bool) or not 0 <= idx < len(trials) for idx in skipped)
          or len(set(skipped)) != len(skipped)):
        return False
    else:
        skipped_list = list(skipped)
    if screen is None:
        return not skipped_list
    if (not isinstance(screen, (list, tuple)) or len(screen) != len(trials)
            or any(not _valid_screen_entry(entry) for entry in screen)):
        return False
    prompt_key = _key(prompt)
    for ch_idx in skipped_list:
        if not all(not run for run in trials[ch_idx]):
            return False
        if not _screen_is_nonspeech(screen[ch_idx], prompt_key):
            return False
    return True


def _can_drop(trials, spans, original, prompt, *, screen=None, skipped=None):
    if not _valid_trials(trials):
        return False
    if not _screen_matches_skipped_channels(screen, trials, prompt, skipped=skipped):
        return False
    if _select(trials, spans, original, prompt, policy=POLICY) is not None:
        return False
    prompt_key = _key(prompt)
    for runs in trials:
        # Inspect every run individually (even if another run reproduced the hallucination)
        # using a conservative speech-presence check that protects short/partial real dialogue.
        speech_runs = sum(1 for run in runs if _has_speech_in_run(run, spans, prompt_key))
        if (len(runs) == 4 and speech_runs >= 2) or (len(runs) == 2 and speech_runs >= 1):
            return False
    return True


def _supports_ct2_batch(model):
    return all(hasattr(model, attr) for attr in (
        "model", "feature_extractor", "hf_tokenizer", "encode", "get_prompt",
        "_split_segments_by_timestamps", "add_word_timestamps",
    ))


def _read_resampled_window(audio, a, b, pad):
    import soundfile as sf
    from scipy.signal import resample_poly

    left = max(0.0, a - pad)
    try:
        info = sf.info(audio)
        if info.channels not in (1, 2) or not 8000 <= info.samplerate <= 192000 or b > info.duration:
            return None
        sr = info.samplerate
        wave, _ = sf.read(audio, start=round(left * sr), stop=min(info.frames, round((b + pad) * sr)),
                          always_2d=True, dtype="float32")
    except (OSError, RuntimeError, ValueError, TypeError):
        return None
    if wave.shape[1] not in (1, 2) or len(wave) < round((b - left) * sr):
        return None
    data = resample_poly(wave, RATE // gcd(sr, RATE), sr // gcd(sr, RATE), axis=0)
    return data, left


def _extract_padded_features(model, clip):
    import numpy as np

    feat = model.feature_extractor(clip)
    nb = model.feature_extractor.nb_max_frames
    content_frames = min(nb, max(1, feat.shape[-1] - 1))
    if feat.shape[-1] < nb:
        feat = np.pad(feat, ((0, 0), (0, nb - feat.shape[-1])))
    elif feat.shape[-1] > nb:
        feat = feat[:, :nb]
    return feat.astype(np.float32, copy=False), content_frames


def _ct2_batch_screen(model, clips, checkpoint):
    import numpy as np
    from faster_whisper.tokenizer import Tokenizer
    from faster_whisper.transcribe import get_suppressed_tokens

    if not clips:
        return []
    tokenizer = Tokenizer(model.hf_tokenizer, model.model.is_multilingual, task="transcribe", language="ja")
    suppress = get_suppressed_tokens(tokenizer, [-1])
    base_prompt = model.get_prompt(tokenizer, previous_tokens=[], without_timestamps=False)
    max_len = min(model.max_length, len(base_prompt) + _SCREEN_MAX_TOKENS)
    out = []
    for start_i in range(0, len(clips), _SCREEN_BATCH_SIZE):
        checkpoint()
        chunk = clips[start_i:start_i + _SCREEN_BATCH_SIZE]
        feats = np.stack([_extract_padded_features(model, c)[0] for c in chunk], axis=0)
        enc = model.encode(feats)
        results = model.model.generate(
            enc,
            [base_prompt.copy() for _ in chunk],
            beam_size=1,
            patience=1.0,
            length_penalty=1.0,
            max_length=max_len,
            suppress_blank=True,
            suppress_tokens=suppress,
            return_scores=True,
            return_no_speech_prob=True,
            sampling_temperature=0.0,
        )
        for res in results:
            seq = res.sequences_ids[0]
            seq_len = len(seq)
            avg_lp = float(res.scores[0]) * seq_len / (seq_len + 1) if seq_len else -5.0
            toks = [t for t in seq if t < tokenizer.timestamp_begin]
            text = tokenizer.decode(toks).strip()
            cr = _compression_ratio(text) if text else 0.0
            out.append([text, round(float(res.no_speech_prob), 4), round(avg_lp, 4), round(float(cr), 3)])
        checkpoint()
    return out


def _ct2_batch_decode_group(model, data, left, spans, previous, pads, chan_indices, checkpoint):
    import numpy as np
    from faster_whisper.tokenizer import Tokenizer
    from faster_whisper.transcribe import get_suppressed_tokens

    a, b = spans[0][0], spans[-1][1]
    n_ch = data.shape[1]
    prompts = (None, previous) if _key(previous) else (None,)
    unique = []
    for ch_idx in chan_indices:
        ch = data[:, ch_idx]
        for pad in pads:
            off = max(0.0, a - pad)
            clip = ch[round((off - left) * RATE):round((b + pad - left) * RATE)].copy()
            unique.append((clip, off))

    tokenizer = Tokenizer(model.hf_tokenizer, model.model.is_multilingual, task="transcribe", language="ja")
    suppress = get_suppressed_tokens(tokenizer, [-1])
    extracted = [_extract_padded_features(model, c) for c, _ in unique]
    feats = np.stack([f for f, _ in extracted], axis=0)
    checkpoint()
    enc = model.encode(feats)
    segment_sizes = [cf for _, cf in extracted]
    durs = [cf / model.frames_per_second for cf in segment_sizes]
    max_new_tokens = min(160, max(32, int((b - a + 2 * max(pads)) * 10)))

    per_prompt_runs = []
    for pr in prompts:
        checkpoint()
        prev_toks = tokenizer.encode(" " + pr.strip()) if pr else []
        prompt = model.get_prompt(tokenizer, previous_tokens=prev_toks, without_timestamps=False)
        max_len = min(model.max_length, len(prompt) + max_new_tokens)
        results = model.model.generate(
            enc,
            [prompt.copy() for _ in range(len(unique))],
            beam_size=5,
            patience=1.0,
            length_penalty=1.0,
            max_length=max_len,
            suppress_blank=True,
            suppress_tokens=suppress,
            return_scores=True,
            return_no_speech_prob=True,
            sampling_temperature=0.0,
        )
        segmented_outputs = []
        for dur, seg_size, res in zip(durs, segment_sizes, results):
            subsegs, _, _ = model._split_segments_by_timestamps(
                tokenizer=tokenizer,
                tokens=res.sequences_ids[0],
                time_offset=0.0,
                segment_size=seg_size,
                segment_duration=dur,
                seek=0,
            )
            segmented_outputs.append([
                dict(
                    text=tokenizer.decode(sub["tokens"]),
                    tokens=sub["tokens"],
                    start=sub["start"],
                    end=sub["end"],
                    seek=0,
                )
                for sub in subsegs
            ])
        model.add_word_timestamps(
            segmented_outputs,
            tokenizer,
            enc,
            segment_sizes,
            prepend_punctuations="\"'“¿([{-",
            append_punctuations="\"'.。,，!！?？:：”)]}、",
            last_speech_timestamp=0.0,
        )
        runs = []
        for (_, off), segs in zip(unique, segmented_outputs):
            runs.append([
                [round(off + float(w["start"]), 3), round(off + float(w["end"]), 3),
                 w["word"], round(float(w["probability"]), 4)]
                for s in segs for w in (s.get("words") or [])
            ])
        per_prompt_runs.append(runs)
        checkpoint()

    ordered = [per_prompt_runs[p_i][c_i] for c_i in range(len(unique)) for p_i in range(len(prompts))]
    per_ch = len(pads) * len(prompts)
    full = [[[] for _ in range(per_ch)] for _ in range(n_ch)]
    for k_idx, ch_idx in enumerate(chan_indices):
        full[ch_idx] = ordered[k_idx * per_ch:(k_idx + 1) * per_ch]
    return full


def _decode(audio, spans, previous, model, checkpoint, *, pads=(1, 5)):
    a, b = spans[0][0], spans[-1][1]
    res = _read_resampled_window(audio, a, b, max(pads))
    if res is None:
        return None
    data, left = res
    prompts = (None, previous) if _key(previous) else (None,)
    trials = []
    for channel in data.T:
        runs = []
        for pad in pads:
            off = max(0.0, a - pad)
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


def _previous_context(blocks, i, start, prompt_key):
    return "".join("".join(b.text) for b in blocks[:i]
                   if start - 40 < _milliseconds(b.timestamp.split(" --> ")[1]) / 1000 <= start
                   and _key("".join(b.text)) not in prompt_key
                   and not re.search("ご視聴|おやすみ", "".join(b.text)))[-80:]


def _should_try_fallback(trials, spans, previous, orig_key, prompt_key):
    if not (_key(previous) and len(spans) == 1 and spans[0][1] - spans[0][0] <= 6.0):
        return False
    # Only retry alternate pads when at least one run already produced a clean non-hallucination split.
    for runs in trials:
        for run in runs:
            if _reproduced([run], orig_key):
                continue
            vote = _split(run, spans)
            if vote and not _is_hallucination_text(_key("".join(vote)), prompt_key, policy=POLICY):
                return True
    return False


def rescue_stereo(raw, audio, model, checkpoint):
    from .cli import DEFAULT_ASMR_INITIAL_PROMPT as prompt

    blocks = parse_srt(raw.decode("utf8"))
    if format_srt(blocks).encode() != raw:
        return None
    target_groups = list(_groups(blocks, prompt))[:MAX_GROUPS]
    if not target_groups:
        return None
    prompt_key = _key(prompt)
    evidence = []

    if _supports_ct2_batch(model):
        # Stage 1: batch-screen all target groups of the track in one greedy GPU pass.
        s1_clips = []
        s1_counts = []
        for _i, spans, _kind in target_groups:
            win = _read_resampled_window(audio, spans[0][0], spans[-1][1], _SCREEN_PAD)
            if win is None:
                s1_counts.append(0)
            else:
                data, _ = win
                s1_counts.append(data.shape[1])
                for ch_idx in range(data.shape[1]):
                    s1_clips.append(data[:, ch_idx].copy())
        s1_results = _ct2_batch_screen(model, s1_clips, checkpoint)
        cursor = 0
        for (i, spans, _kind), n_ch in zip(target_groups, s1_counts):
            if n_ch == 0:
                continue
            g_screen = s1_results[cursor:cursor + n_ch]
            cursor += n_ch
            orig_key = _key("".join(blocks[i].text))
            esc_chans = [c for c, entry in enumerate(g_screen)
                         if not _screen_is_nonspeech(entry, prompt_key)]
            if not esc_chans:
                evidence.append(dict(first=i + 1, action="drop", side=None, screen=g_screen))
                continue
            skipped_chans = [c for c in range(n_ch) if c not in esc_chans]
            # Stage 2: shared-encoder batched consensus only on escalated channels.
            # Short single cues (<=4s) try tighter pads (0.5, 1.5) first to avoid pulling in adjacent sighs/loops.
            a, b = spans[0][0], spans[-1][1]
            short_single = len(spans) == 1 and (b - a) <= 4.0
            primary_pads, fallback_pads = ((0.5, 1.5), (1, 5)) if short_single else ((1, 5), (0.5, 1.5))
            win2 = _read_resampled_window(audio, a, b, max(primary_pads))
            if win2 is None:
                continue
            data2, left2 = win2
            previous = _previous_context(blocks, i, a, prompt_key)
            trials = _ct2_batch_decode_group(model, data2, left2, spans, previous, primary_pads, esc_chans, checkpoint)
            selection = _select(trials, spans, orig_key, prompt)
            if selection:
                evidence.append(dict(first=i + 1, action="replace", side=selection[0],
                                     trials=trials, screen=g_screen, skipped=skipped_chans))
                continue
            fallback_trials = None
            if _should_try_fallback(trials, spans, previous, orig_key, prompt_key):
                win_fb = _read_resampled_window(audio, a, b, max(fallback_pads))
                if win_fb is not None:
                    data_fb, left_fb = win_fb
                    fallback_trials = _ct2_batch_decode_group(
                        model, data_fb, left_fb, spans, previous, fallback_pads, esc_chans, checkpoint)
                    fb_selection = _select(fallback_trials, spans, orig_key, prompt)
                    if fb_selection:
                        evidence.append(dict(first=i + 1, action="replace", side=fb_selection[0],
                                             trials=fallback_trials, screen=g_screen, skipped=skipped_chans))
                        continue
            if _can_drop(trials, spans, orig_key, prompt, screen=g_screen, skipped=skipped_chans) and (
                    fallback_trials is None
                    or _can_drop(fallback_trials, spans, orig_key, prompt, screen=g_screen, skipped=skipped_chans)):
                evidence.append(dict(first=i + 1, action="drop", side=None,
                                     trials=trials, screen=g_screen, skipped=skipped_chans))
    else:
        for i, spans, _kind in target_groups:
            previous = _previous_context(blocks, i, spans[0][0], prompt_key)
            trials = _decode(audio, spans, previous, model, checkpoint)
            if not trials:
                continue
            orig_key = _key("".join(blocks[i].text))
            selection = _select(trials, spans, orig_key, prompt)
            if selection:
                evidence.append(dict(first=i + 1, action="replace", side=selection[0], trials=trials))
                continue
            fallback_trials = None
            if _should_try_fallback(trials, spans, previous, orig_key, prompt_key):
                fallback_trials = _decode(audio, spans, previous, model, checkpoint, pads=(0.5, 1.5))
                if fallback_trials:
                    fb_selection = _select(fallback_trials, spans, orig_key, prompt)
                    if fb_selection:
                        evidence.append(dict(first=i + 1, action="replace", side=fb_selection[0],
                                             trials=fallback_trials))
                        continue
            if _can_drop(trials, spans, orig_key, prompt) and (
                    fallback_trials is None or _can_drop(fallback_trials, spans, orig_key, prompt)):
                evidence.append(dict(first=i + 1, action="drop", side=None, trials=trials))

    if not evidence:
        return None
    # Never drop every subtitle block; an empty SRT fails downstream validation.
    groups_by_first = {i + 1: len(spans) for i, spans, _ in target_groups}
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
        if policy == POLICY_V1 and (action != "replace" or "screen" in item or "skipped" in item):
            raise ValueError("v1 rescue policy only supports replace")
        if action == "replace":
            screen = item.get("screen")
            skipped = item.get("skipped")
            if policy == POLICY and not _screen_matches_skipped_channels(screen, item["trials"], prompt, skipped=skipped):
                raise ValueError("stereo screen mismatch")
            choice = _select(item["trials"], spans, orig_key, prompt, policy=policy)
            if not choice or choice[0] != item["side"]:
                raise ValueError("stereo consensus mismatch")
            for j, text in enumerate(choice[1], i):
                replacements[j] = text
        elif action == "drop":
            if item.get("side") is not None:
                raise ValueError("hallucination drop mismatch")
            has_trials = "trials" in item
            has_screen = "screen" in item
            if has_trials:
                if not _can_drop(item["trials"], spans, orig_key, prompt,
                                 screen=item.get("screen"), skipped=item.get("skipped")):
                    raise ValueError("hallucination drop mismatch")
            elif has_screen:
                if "skipped" in item or not _can_drop_screen(item["screen"], prompt):
                    raise ValueError("screen drop mismatch")
            else:
                raise ValueError("missing drop evidence")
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
