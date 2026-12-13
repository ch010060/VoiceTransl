"""Zero-input per-Work vocabulary extraction for Whisper initial_prompt biasing."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import re

_CV_BLOCK_RE = re.compile(r"[\(（\[【]\s*CV[\.．:\s][^\)）\]】]*[\)）\]】]", re.IGNORECASE)
_CODE_RE = re.compile(r"\b[RBV]J\d+\b", re.IGNORECASE)
_EXT_RE = re.compile(r"\.(?:flac|wav|mp3|m4a|ogg|opus|aac)$", re.IGNORECASE)
_SE_TAG_RE = re.compile(r"[\(（\[【]?\s*(?:SE\s*(?:なし|無し|あり|有り|cut)|効果音(?:なし|カット)?|音声のみ)\s*[\)）\]】]?", re.IGNORECASE)
_HONORIFIC_RE = re.compile(
    r"(?<![一-龥ぁ-んァ-ヶー])([一-龥ァ-ヶー]{2,6}(?:様|ちゃん|くん|さん|先生|先輩))"
)
_KATAKANA_RE = re.compile(r"[ァ-ヶー]{3,12}")

# Generic honorific titles/pronouns that are not specific character names.
_GENERIC_HONORIFICS = frozenset({
    "おじ様", "お兄様", "お姉様", "ご主人様", "お嬢様", "旦那様", "奥様", "貴方様",
    "お前様", "あなた様", "お客様", "神様", "王様", "姫様", "女王様", "お母様", "お父様",
    "お母さん", "お父さん", "お姉さん", "お兄さん", "おじさん", "おばさん", "お姉ちゃん", "お兄ちゃん",
})

# Substrings indicating ASMR packaging, audio tags, or generic genre words rather than proper names.
_KATAKANA_NOISE_SUBSTRINGS = (
    "トラック", "プロローグ", "エピローグ", "オリジナル", "バイノーラル", "ループ",
    "ボイス", "モノラル", "ステレオ", "フリートーク", "ダミーヘッド", "バージョン",
    "カット", "タイトル", "エンディング", "ボーナス", "スペシャル", "パート",
    "シーン", "チャプター", "イメージ", "サウンド", "オーディオ", "イヤホン",
    "ヘッドホン", "カウント", "メッセージ", "クレジット", "ショート", "ロング",
    "ノーマル", "ハード", "ソフト", "エクストラ", "シークレット", "ハーレム",
    "ルーム", "エフェクト", "モード", "アプリ", "ダブル", "スタジオ", "オナニー",
    "セックス", "フェラ", "アナル", "オナホ", "スライム", "サキュバス", "メスガキ",
    "スケベ", "チンカス", "ルーティーン", "ディレクター", "アナザー", "メイン",
    "サンプル", "マスター", "ミックス", "ノイズ", "フィルター", "マイク", "アイドル",
    "ホールド", "マッサージ", "シャワー", "パイズリ", "クンニ", "クリトリス",
    "オッパイ", "マンコ", "チンポ", "ママ", "パパ", "センセイ", "オマケ", "テスト",
    "ダウナー", "ツンデレ", "ヤンデレ", "クーデレ", "ギャル", "メイド", "ナース",
    "バニー", "シスター", "エルフ", "ケモミミ", "ビッチ", "ヒロイン", "ストーリー",
    "シチュエーション", "プレイ", "オプション", "コース", "サービス", "メニュー",
    "タイム", "リラクゼーション", "ヒーリング", "リフレ", "エステ", "サロン",
    "ガイド", "ドラマ", "シリーズ", "コレクション", "アーカイブ", "ラブラブ",
    "ヌルヌル", "ハメ", "キス", "アラーム", "サンドイッチ", "チャンス", "ドレイン",
    "クール", "ファン", "ケダモノ",
)


def _extract_cv_names(text: str) -> set[str]:
    names: set[str] = set()
    for match in _CV_BLOCK_RE.finditer(text):
        inner = re.sub(r"^[\(（\[【]\s*CV[\.．:\s]*|[\)）\]】]$", "", match.group(0), flags=re.IGNORECASE)
        for part in re.split(r"[,、/／・&\s]+", inner):
            part = part.strip()
            if len(part) >= 2:
                names.add(part)
    return names


def _clean_label(text: str) -> str:
    cleaned = _EXT_RE.sub("", text)
    cleaned = _CV_BLOCK_RE.sub(" ", cleaned)
    cleaned = _CODE_RE.sub(" ", cleaned)
    cleaned = _SE_TAG_RE.sub(" ", cleaned)
    return cleaned


def _valid_katakana(term: str) -> bool:
    if not term or term.startswith("ー") or set(term) <= {"ー"}:
        return False
    return not any(noise in term for noise in _KATAKANA_NOISE_SUBSTRINGS)


def _valid_honorific(term: str) -> bool:
    if not term or term in _GENERIC_HONORIFICS:
        return False
    stem = re.sub(r"(?:様|ちゃん|くん|さん|先生|先輩)$", "", term)
    return bool(stem) and not any(noise in stem for noise in _KATAKANA_NOISE_SUBSTRINGS)


def extract_work_vocabulary(
    work_name: str,
    track_names: Sequence[str],
    *,
    max_terms: int = 6,
    max_chars: int = 40,
) -> tuple[str, ...]:
    """Extract high-confidence character/proper-noun terms from a Work's folder and track names."""
    cv_names = _extract_cv_names(work_name)
    for raw in track_names:
        cv_names.update(_extract_cv_names(raw))
    # Deduplicate SE-cut/format variants of the same track name before counting frequency.
    unique_labels = list(dict.fromkeys(_clean_label(raw).strip() for raw in (work_name, *track_names)))
    counts: Counter[str] = Counter()
    honorific_terms: set[str] = set()
    first_seen: dict[str, int] = {}
    order = 0

    for cleaned in unique_labels:
        if not cleaned:
            continue
        seen_in_item: set[str] = set()
        for match in _HONORIFIC_RE.finditer(cleaned):
            term = match.group(1)
            stem = re.sub(r"(?:様|ちゃん|くん|さん|先生|先輩)$", "", term)
            if not _valid_honorific(term) or stem in cv_names or term in seen_in_item:
                continue
            seen_in_item.add(term)
            honorific_terms.add(term)
            counts[term] += 1
            if term not in first_seen:
                first_seen[term] = order
                order += 1
        for match in _KATAKANA_RE.finditer(cleaned):
            term = match.group(0)
            if not _valid_katakana(term) or term in cv_names or term in seen_in_item:
                continue
            seen_in_item.add(term)
            counts[term] += 1
            if term not in first_seen:
                first_seen[term] = order
                order += 1

    # Honorific names are accepted at count >= 1; bare katakana requires >= 2 distinct labels to avoid one-off noise.
    candidates = [
        term
        for term in counts
        if term in honorific_terms or counts[term] >= 2
    ]
    ranked = sorted(candidates, key=lambda t: (-counts[t], first_seen[t]))
    selected: list[str] = []
    used_chars = 0
    for term in ranked:
        if any(term in existing or existing in term for existing in selected):
            continue
        cost = len(term) + (1 if selected else 0)
        if len(selected) >= max_terms or (selected and used_chars + cost > max_chars):
            break
        selected.append(term)
        used_chars += cost
    return tuple(selected)


_HONORIFIC_SUFFIX_RE = re.compile(r"(?:様|ちゃん|くん|さん|先生|先輩)$")
_PURE_KATAKANA_RE = re.compile(r"^[ァ-ヶー]{3,12}$")


def normalize_glossary_term(term: str) -> str:
    """Normalize a proper-noun term for translation glossaries.

    Strips honorific suffixes from pure-katakana names (>=3 chars) so one entry
    (e.g. ``メンデル``) locks both ``メンデル様`` and bare ``メンデル``, while keeping
    kanji honorific forms (e.g. ``敦矢様``) intact to avoid colliding with common words.
    """
    cleaned = term.strip()
    if not cleaned:
        return ""
    stem = _HONORIFIC_SUFFIX_RE.sub("", cleaned)
    if stem != cleaned and _PURE_KATAKANA_RE.match(stem) and _valid_katakana(stem):
        return stem
    return cleaned


def extract_srt_glossary_terms(
    texts: Sequence[str],
    *,
    existing_terms: Sequence[str] = (),
    max_terms: int = 8,
) -> tuple[str, ...]:
    """Combine Work-level terms with repeated honorific names found in a track's Japanese SRT."""
    selected: list[str] = []

    def _add(raw_term: str) -> None:
        norm = normalize_glossary_term(raw_term)
        if not norm or len(selected) >= max_terms:
            return
        if any(norm == existing or norm in existing or existing in norm for existing in selected):
            return
        selected.append(norm)

    for term in existing_terms:
        _add(term)

    # Scan SRT lines for repeated honorific character names (count >= 2 distinct lines).
    line_counts: Counter[str] = Counter()
    first_seen: dict[str, int] = {}
    order = 0
    for raw_line in texts:
        seen_in_line: set[str] = set()
        for match in _HONORIFIC_RE.finditer(raw_line):
            term = match.group(1)
            stem = _HONORIFIC_SUFFIX_RE.sub("", term)
            if len(stem) < 2 or not _valid_honorific(term):
                continue
            norm = normalize_glossary_term(term)
            if not norm or norm in seen_in_line:
                continue
            seen_in_line.add(norm)
            line_counts[norm] += 1
            if norm not in first_seen:
                first_seen[norm] = order
                order += 1

    ranked = sorted(
        (term for term, count in line_counts.items() if count >= 2),
        key=lambda t: (-line_counts[t], first_seen[t]),
    )
    for term in ranked:
        _add(term)
    return tuple(selected)


def build_work_initial_prompt(
    base_prompt: str | None,
    work_name: str,
    track_names: Sequence[str],
    *,
    max_terms: int = 6,
    max_chars: int = 40,
) -> str | None:
    """Append extracted Work terms to Whisper's initial_prompt; returns None when disabled."""
    if base_prompt is None:
        return None
    terms = [
        term
        for term in extract_work_vocabulary(work_name, track_names, max_terms=max_terms, max_chars=max_chars)
        if term not in base_prompt
    ]
    if not terms:
        return base_prompt
    return f"{base_prompt}固有名詞：{'、'.join(terms)}。"
