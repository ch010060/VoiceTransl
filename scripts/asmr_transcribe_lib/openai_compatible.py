from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from urllib.parse import urlsplit, urlunsplit

import httpx


class OpenAICompatibleError(RuntimeError):
    pass


class ModelNotFoundError(OpenAICompatibleError):
    pass


def endpoint_url(base_url: str, suffix: str) -> str:
    return f"{base_url.rstrip('/')}/{suffix.lstrip('/')}"


def preflight_model(base_url: str, model: str, *, client: httpx.Client | None = None, timeout: float = 30.0) -> None:
    owns_client = client is None
    active_client = client or httpx.Client(timeout=timeout)
    try:
        response = active_client.get(endpoint_url(base_url, "models"))
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data")
        if not isinstance(data, list):
            raise OpenAICompatibleError("unsupported /models response shape: expected top-level data list")
        model_ids = []
        for item in data:
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                model_ids.append(item["id"])
        if model not in model_ids:
            raise ModelNotFoundError(f"model not found in /models: {model}")
    except httpx.HTTPError as exc:
        raise OpenAICompatibleError(f"models endpoint request failed: {exc}") from exc
    finally:
        if owns_client:
            active_client.close()


def probe_server_slots(
    base_url: str,
    *,
    client: httpx.Client | None = None,
    timeout: float = 2.0,
) -> int | None:
    """Read-only probe of llama-server /props total_slots; returns None if unavailable."""
    try:
        parts = urlsplit(base_url)
        if parts.scheme not in {"http", "https"} or not parts.netloc:
            return None
        props_url = urlunsplit((parts.scheme, parts.netloc, "/props", "", ""))
    except Exception:
        return None
    owns_client = client is None
    active_client = client or httpx.Client(timeout=timeout)
    try:
        response = active_client.get(props_url, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
        slots = payload.get("total_slots") if isinstance(payload, dict) else None
        if isinstance(slots, int) and not isinstance(slots, bool) and slots >= 1:
            return slots
        return None
    except Exception:
        return None
    finally:
        if owns_client:
            active_client.close()


DEFAULT_MAX_TOKENS_CAP = 768
DEFAULT_FREQUENCY_PENALTY = 0.1
DEFAULT_HISTORY_MAX_LINES = 4
DEFAULT_HISTORY_MAX_CHARS = 300

# Sakura v1.0 native prompt (see GalTransl/Backend/Prompts.py). Sakura is trained on
# newline-separated text, not JSON, so one subtitle per line maps back reliably.
SAKURA_SYSTEM_PROMPT = (
    "你是一个轻小说翻译模型，可以流畅通顺地以日本轻小说的风格将日文翻译成简体中文，"
    "并联系上下文正确使用人称代词，注意不要擅自添加原文中没有的代词，也不要擅自增加或减少换行。"
)
SAKURA_USER_PREFIX = "将下面的日文文本翻译成中文："
SAKURA_GLOSSARY_PREFIX = "根据以下术语表（可以为空）：\n"
SAKURA_GLOSSARY_USER_PREFIX = "将下面的日文文本根据对应关系和备注翻译成中文："
SAKURA_GLOSSARY_RESOLVE_PREFIX = (
    "将下面每行的日文专有名词或人名翻译成简体中文，保持行数一一对应，不要添加解释：\n"
)
SAKURA_QWEN3_MODEL = "sakura-14b-qwen3-v2.0beta1-q4km.gguf"
SAKURA_QWEN3_CHUNK_SIZE = 10


def is_sakura_model(model: str) -> bool:
    return "sakura" in str(model).lower()


def _valid_glossary_value(src: str, dst: str) -> str | None:
    cleaned = dst.strip().strip("「」『』\"'。，、！？!? ")
    if (not cleaned or "\n" in cleaned or "\r" in cleaned
            or "->" in cleaned or "#" in cleaned or ":" in cleaned or "：" in cleaned
            or any("\u3040" <= ch <= "\u30ff" for ch in cleaned)
            or len(cleaned) > max(12, len(src) * 2)):
        return None
    return cleaned


def _filter_chunk_glossary(
    lines: Sequence[str],
    glossary: Mapping[str, str] | None,
) -> list[tuple[str, str]]:
    if not glossary:
        return []
    joined = "\n".join(lines)
    active: list[tuple[str, str]] = []
    for raw_src, raw_dst in glossary.items():
        src = str(raw_src).strip()
        dst = str(raw_dst).strip()
        if (not src or not dst or "\n" in src or "\r" in src or "->" in src
                or "\n" in dst or "\r" in dst or "->" in dst):
            continue
        if src in joined:
            active.append((src, dst))
    return active


def resolve_sakura_glossary(
    *,
    base_url: str,
    model: str,
    terms: Sequence[str],
    client: httpx.Client | None = None,
    timeout: float = 30.0,
) -> dict[str, str]:
    """Resolve a small list of Japanese proper nouns to consistent Simplified Chinese via Sakura."""
    clean_terms = [t.strip() for t in dict.fromkeys(terms) if t and t.strip() and "\n" not in t and "\r" not in t]
    if not clean_terms:
        return {}
    owns_client = client is None
    active_client = client or httpx.Client(timeout=timeout)
    try:
        prompt_lines = [f"「{term}」" for term in clean_terms]
        response = active_client.post(
            endpoint_url(base_url, "chat/completions"),
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": SAKURA_SYSTEM_PROMPT},
                    {"role": "user", "content": SAKURA_GLOSSARY_RESOLVE_PREFIX + "\n".join(prompt_lines)},
                ],
                "temperature": 0.0,
                "top_p": 0.3,
                "frequency_penalty": 0.0,
                "max_tokens": max(32, min(256, len(clean_terms) * 16)),
            },
            timeout=timeout,
        )
        response.raise_for_status()
        try:
            payload = response.json()
        except ValueError as exc:
            raise OpenAICompatibleError(f"glossary response is not valid JSON: {exc}") from exc
        try:
            choice = payload["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise OpenAICompatibleError("unsupported glossary chat/completions response shape") from exc
        if choice.get("finish_reason") == "length":
            raise OpenAICompatibleError("glossary resolution truncated at max_tokens")
        if not isinstance(content, str):
            raise OpenAICompatibleError("glossary chat/completions content must be a string")
        translated = parse_translation_content(content, expected_count=len(clean_terms), source_texts=clean_terms)
        resolved: dict[str, str] = {}
        for src, dst in zip(clean_terms, translated):
            valid = _valid_glossary_value(src, dst)
            if valid is not None:
                resolved[src] = valid
        return resolved
    except httpx.HTTPError as exc:
        raise OpenAICompatibleError(f"glossary resolution request failed: {exc}") from exc
    finally:
        if owns_client:
            active_client.close()


def to_prompt_lines(texts: Sequence[str]) -> list[str]:
    # Multi-line SRT blocks are flattened so each block is exactly one prompt line.
    return [" ".join(part.strip() for part in text.splitlines() if part.strip()) for text in texts]


def estimate_max_tokens(texts: Sequence[str], *, cap: int = DEFAULT_MAX_TOKENS_CAP) -> int:
    # Without a cap llama-server generates until the slot is full, then context-shifts
    # (dropping the system prompt) and loops forever when Sakura degenerates.
    input_chars = sum(len(line) + 1 for line in to_prompt_lines(texts))
    return max(64, min(cap, 64 + int(input_chars * 1.5)))


def _bounded_history_messages(
    history: tuple[Sequence[str], Sequence[str]] | None,
    *,
    max_lines: int = DEFAULT_HISTORY_MAX_LINES,
    max_chars: int = DEFAULT_HISTORY_MAX_CHARS,
) -> list[dict[str, str]]:
    if not history:
        return []
    raw_src, raw_dst = history
    pairs = list(zip(to_prompt_lines(raw_src), to_prompt_lines(raw_dst)))
    if not pairs:
        return []
    kept: list[tuple[str, str]] = []
    used_chars = 0
    for src, dst in reversed(pairs[-max_lines:]):
        if not src or not dst:
            continue
        cost = len(src) + len(dst) + 2
        if used_chars + cost > max_chars:
            break
        kept.append((src, dst))
        used_chars += cost
    if not kept:
        return []
    kept.reverse()
    return [
        {"role": "user", "content": SAKURA_USER_PREFIX + "\n".join(s for s, _ in kept)},
        {"role": "assistant", "content": "\n".join(d for _, d in kept)},
    ]


def chat_completion_json_array(
    *,
    base_url: str,
    model: str,
    texts: Sequence[str],
    client: httpx.Client | None = None,
    timeout: float = 120.0,
    max_tokens: int | None = None,
    frequency_penalty: float = DEFAULT_FREQUENCY_PENALTY,
    history: tuple[Sequence[str], Sequence[str]] | None = None,
    glossary: Mapping[str, str] | None = None,
) -> list[str]:
    owns_client = client is None
    active_client = client or httpx.Client(timeout=timeout)
    try:
        lines = to_prompt_lines(texts)
        active_glossary = _filter_chunk_glossary(lines, glossary)
        if active_glossary:
            glossary_block = "\n".join(f"{src}->{dst}" for src, dst in active_glossary)
            prefix = f"{SAKURA_GLOSSARY_PREFIX}{glossary_block}\n{SAKURA_GLOSSARY_USER_PREFIX}"
        else:
            prefix = SAKURA_USER_PREFIX
        if model == SAKURA_QWEN3_MODEL:
            # Frame each cue separately and keep previous dialogue out of this request.
            history = None
            prefix += "\n"
            lines = [f"「{line}」" for line in lines]
        messages = [
            {"role": "system", "content": SAKURA_SYSTEM_PROMPT},
            *_bounded_history_messages(history),
            {"role": "user", "content": prefix + "\n".join(lines)},
        ]
        response = active_client.post(
            endpoint_url(base_url, "chat/completions"),
            json={
                "model": model,
                "messages": messages,
                # Sakura-recommended sampling; frequency_penalty breaks repetition loops.
                "temperature": 0.1,
                "top_p": 0.3,
                "frequency_penalty": frequency_penalty,
                "max_tokens": max_tokens if max_tokens is not None else estimate_max_tokens(lines),
            },
        )
        response.raise_for_status()
        payload = response.json()
        try:
            choice = payload["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise OpenAICompatibleError("unsupported chat/completions response shape") from exc
        if choice.get("finish_reason") == "length":
            raise OpenAICompatibleError("chat/completions output truncated at max_tokens (likely repetition loop)")
        translated = parse_translation_content(content, expected_count=len(texts), source_texts=texts)
        if model == SAKURA_QWEN3_MODEL:
            for i, (source, output) in enumerate(zip(texts, translated)):
                if (output.startswith("「「") and output.endswith("」」")
                        and output.count("「") == source.count("「") + 1
                        and output.count("」") == source.count("」") + 1):
                    translated[i] = output[1:-1]
        return translated
    except httpx.HTTPError as exc:
        raise OpenAICompatibleError(f"chat/completions request failed: {exc}") from exc
    finally:
        if owns_client:
            active_client.close()


def parse_translation_content(
    content: str,
    *,
    expected_count: int,
    source_texts: Sequence[str] | None = None,
) -> list[str]:
    if not content.lstrip().startswith("["):
        lines = _parse_plain_line_translations(content, expected_count=expected_count, source_texts=source_texts)
        if lines is None:
            raise OpenAICompatibleError(f"translation count mismatch: expected {expected_count} lines")
        return lines
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        parsed = _parse_plain_line_translations(content, expected_count=expected_count, source_texts=source_texts)
        if parsed is None:
            raise OpenAICompatibleError(f"chat/completions content is not valid JSON: {exc}") from exc
        return parsed

    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise OpenAICompatibleError("chat/completions content must be a JSON array of strings")
    if len(parsed) != expected_count:
        raise OpenAICompatibleError(f"translation count mismatch: expected {expected_count}, got {len(parsed)}")
    return parsed


def _parse_plain_line_translations(
    content: str,
    *,
    expected_count: int,
    source_texts: Sequence[str] | None = None,
) -> list[str] | None:
    raw_lines = [line.strip() for line in content.splitlines() if line.strip()]
    if len(raw_lines) != expected_count:
        return None
    if source_texts is None:
        return [_strip_translation_quotes(line) for line in raw_lines]
    return [_strip_translation_quotes(line, source=src) for line, src in zip(raw_lines, source_texts)]


def _strip_translation_quotes(text: str, *, source: str | None = None) -> str:
    pairs = [("「", "」"), ("『", "』"), ('"', '"'), ("'", "'")]
    stripped = text.strip()
    source_stripped = source.strip() if source is not None else None
    changed = True
    while changed and len(stripped) >= 2:
        changed = False
        for left, right in pairs:
            if stripped.startswith(left) and stripped.endswith(right):
                if source_stripped is not None and source_stripped.startswith(left) and source_stripped.endswith(right):
                    break
                stripped = stripped[len(left) : -len(right)].strip()
                changed = True
                break
    return stripped
