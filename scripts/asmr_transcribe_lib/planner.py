from __future__ import annotations

from dataclasses import replace
from difflib import SequenceMatcher
from functools import lru_cache
import os
from pathlib import Path
import re
import unicodedata

from .models import AudioTask
from .scan_cache import current_phase, path_exists, record_dir_entries

AUDIO_EXTENSIONS = {".mp3", ".flac", ".wav"}
ALTERNATE_SUBTITLE_EXTENSIONS = (".vtt", ".ass", ".ssa", ".lrc")
AUDIO_REPRESENTATIVE_PRIORITY = {".flac": 0, ".wav": 1, ".mp3": 2}


def discover_audio_tasks(root: Path | str) -> list[AudioTask]:
    root_path = Path(root).expanduser().resolve()
    if not root_path.exists():
        raise FileNotFoundError(f"root path does not exist: {root_path}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"root path is not a directory: {root_path}")

    tasks: list[AudioTask] = []

    with os.scandir(root_path) as it:
        root_entries = list(it)
    record_dir_entries(root_path, root_entries)
    work_dirs = sorted(
        [Path(entry.path) for entry in root_entries if entry.is_dir(follow_symlinks=True)],
        key=lambda path: path.name.casefold(),
    )
    for work_dir in work_dirs:
        tasks.extend(_discover_work_tasks(root_path, work_dir, work_dir.name))

    root_entry_names = {os.path.normcase(entry.name) for entry in root_entries}
    root_audio_files = sorted(
        [Path(entry.path) for entry in root_entries if entry.is_file(follow_symlinks=True) and _is_audio(Path(entry.path))],
        key=lambda path: path.name.casefold(),
    )
    for audio_path in root_audio_files:
        tasks.append(_build_task(root_path, root_path, "_root", audio_path, dir_names={root_path: root_entry_names}))

    return tasks


def _discover_work_tasks(root_path: Path, work_dir: Path, work_name: str) -> list[AudioTask]:
    dir_names: dict[Path, set[str]] = {}
    audio_list: list[Path] = []
    stack = [work_dir]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                entries = list(it)
        except OSError:
            continue
        record_dir_entries(current, entries)
        dir_names[current] = {os.path.normcase(entry.name) for entry in entries}
        subdirs = []
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    subdirs.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=True):
                    p = Path(entry.path)
                    if _is_audio(p):
                        audio_list.append(p)
            except OSError:
                continue
        stack.extend(reversed(subdirs))
    audio_files = sorted(
        audio_list,
        key=lambda path: path.relative_to(work_dir).as_posix().casefold(),
    )
    tasks = [_build_task(root_path, work_dir, work_name, audio_path, dir_names=dir_names) for audio_path in audio_files]
    return _dedupe_same_stem_audio(tasks, work_dir)


def _dedupe_same_stem_audio(tasks: list[AudioTask], work_dir: Path) -> list[AudioTask]:
    grouped = _group_same_content_tasks(tasks)

    replacements: dict[Path, AudioTask] = {}
    for duplicate_tasks in grouped:
        if len(duplicate_tasks) < 2:
            continue

        existing_subtitle = _best_existing_subtitle_source(duplicate_tasks)
        if existing_subtitle is not None:
            for task in duplicate_tasks:
                if path_exists(task.final_srt_path):
                    continue
                replacements[task.audio_path] = replace(
                    task,
                    status="skipped",
                    action="copy_existing_subtitle",
                    reason=f"existing_duplicate_subtitle:{existing_subtitle.suffix.lower()}",
                    existing_subtitle_path=existing_subtitle,
                )
            continue

        representative = _choose_representative_audio(duplicate_tasks, work_dir)
        for task in duplicate_tasks:
            if task.audio_path == representative.audio_path:
                continue
            replacements[task.audio_path] = replace(
                task,
                status="skipped",
                action="copy_duplicate_audio_subtitle",
                reason=f"duplicate_audio:{representative.audio_path.relative_to(work_dir).as_posix()}",
                existing_subtitle_path=representative.final_srt_path,
            )

    return [replacements.get(task.audio_path, task) for task in tasks]


def _group_same_content_tasks(tasks: list[AudioTask]) -> list[list[AudioTask]]:
    if not tasks:
        return []
    phase = current_phase()
    identity = tuple(task.audio_path for task in tasks)
    if phase is not None and identity in phase.groups:
        return [[tasks[index] for index in row] for row in phase.groups[identity]]

    keys = [_content_stem_key(task.audio_path.stem) for task in tasks]
    parents = list(range(len(tasks)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    if _same_content_task is _DEFAULT_SAME_CONTENT_TASK:
        parent_dirs = [task.audio_path.parent for task in tasks]
        comp_stems = [_comparison_stem(key) for key in keys]
        comp_lens = [len(stem) for stem in comp_stems]
        comp_nums = [_stem_digits(stem) for stem in comp_stems]
        for left in range(len(tasks)):
            left_key = keys[left]
            left_dir = parent_dirs[left]
            left_comp = comp_stems[left]
            left_len = comp_lens[left]
            left_nums = comp_nums[left]
            for right in range(left + 1, len(tasks)):
                if find(left) == find(right):
                    continue
                if left_key == keys[right]:
                    union(left, right)
                    continue
                if left_dir == parent_dirs[right]:
                    continue
                right_comp = comp_stems[right]
                if left_comp == right_comp:
                    union(left, right)
                    continue
                right_len = comp_lens[right]
                min_len = left_len if left_len < right_len else right_len
                if min_len < 8:
                    continue
                # Exact necessary length bound for SequenceMatcher.ratio() >= 0.88.
                if 2 * min_len < 0.88 * (left_len + right_len):
                    continue
                right_nums = comp_nums[right]
                if left_nums and right_nums and left_nums != right_nums:
                    continue
                matcher = SequenceMatcher(None, left_comp, right_comp)
                if matcher.real_quick_ratio() < 0.88 or matcher.quick_ratio() < 0.88:
                    continue
                if matcher.ratio() >= 0.88:
                    union(left, right)
    else:
        for left in range(len(tasks)):
            for right in range(left + 1, len(tasks)):
                if _same_content_task(tasks[left], keys[left], tasks[right], keys[right]):
                    union(left, right)

    grouped: dict[int, list[int]] = {}
    for index in range(len(tasks)):
        grouped.setdefault(find(index), []).append(index)
    rows = tuple(tuple(row) for row in grouped.values())
    if phase is not None:
        phase.groups[identity] = rows
    return [[tasks[index] for index in row] for row in rows]


def _same_content_task(left_task: AudioTask, left_key: str, right_task: AudioTask, right_key: str) -> bool:
    if left_key == right_key:
        return True
    if left_task.audio_path.parent == right_task.audio_path.parent:
        return False
    return _same_content_stem(left_key, right_key)


_DEFAULT_SAME_CONTENT_TASK = _same_content_task


def _best_existing_subtitle_source(tasks: list[AudioTask]) -> Path | None:
    candidates: list[Path] = []
    for task in tasks:
        if path_exists(task.final_srt_path):
            candidates.append(task.final_srt_path)
        elif task.existing_subtitle_path is not None and path_exists(task.existing_subtitle_path):
            candidates.append(task.existing_subtitle_path)
    if not candidates:
        return None
    return min(candidates, key=lambda path: (_subtitle_priority(path), path.as_posix().casefold()))


def _choose_representative_audio(tasks: list[AudioTask], work_dir: Path) -> AudioTask:
    return min(
        tasks,
        key=lambda task: (
            AUDIO_REPRESENTATIVE_PRIORITY.get(task.audio_path.suffix.lower(), 99),
            task.audio_path.relative_to(work_dir).as_posix().casefold(),
        ),
    )


def _subtitle_priority(path: Path) -> int:
    suffix = path.suffix.lower()
    if suffix == ".srt":
        return 0
    try:
        return 1 + ALTERNATE_SUBTITLE_EXTENSIONS.index(suffix)
    except ValueError:
        return 99


def _content_stem_key(stem: str) -> str:
    normalized = unicodedata.normalize("NFKC", stem).casefold()
    normalized = normalized.replace("ＳＥ", "se")
    normalized = re.sub(r"^[\s_\-－–—]*[【\[\(（]?\s*se\s*(?:なし|無し|ナシ|無)[】\]\)）]?[\s_\-－–—]*", "", normalized)
    normalized = re.sub(r"[\s_\-－–—]*[【\[\(（]\s*se\s*(?:なし|無し|ナシ|無)\s*[】\]\)）]\s*$", "", normalized)
    normalized = re.sub(r"[\s_\-－–—]+se\s*(?:なし|無し|ナシ|無)\s*$", "", normalized)
    # SEcut is a mastering variant of the same named base track. Match only a
    # complete trailing tag, never an arbitrary word containing 'secut'.
    normalized = re.sub(r"[\s_\-－–—]*[\(（\[【]\s*se\s*cut\s*[\)）\]】]\s*$", "", normalized)
    normalized = re.sub(r"[\s_\-－–—]+se\s*cut\s*$", "", normalized)
    return normalized.strip(" _-－–—")


def _same_content_stem(left: str, right: str) -> bool:
    if left == right:
        return True

    left_comp = _comparison_stem(left)
    right_comp = _comparison_stem(right)
    if left_comp == right_comp:
        return True
    left_len, right_len = len(left_comp), len(right_comp)
    min_len = left_len if left_len < right_len else right_len
    if min_len < 8 or 2 * min_len < 0.88 * (left_len + right_len):
        return False

    left_numbers = _stem_digits(left_comp)
    right_numbers = _stem_digits(right_comp)
    if left_numbers and right_numbers and left_numbers != right_numbers:
        return False

    matcher = SequenceMatcher(None, left_comp, right_comp)
    if matcher.real_quick_ratio() < 0.88 or matcher.quick_ratio() < 0.88:
        return False
    return matcher.ratio() >= 0.88


@lru_cache(maxsize=8192)
def _comparison_stem(stem: str) -> str:
    normalized = unicodedata.normalize("NFKC", stem).casefold()
    return re.sub(r"[\s_\-－–—【】\[\]\(\)（）「」『』・,，.。!！?？:：;；'\"“”‘’&＆/\\]+", "", normalized)


@lru_cache(maxsize=8192)
def _stem_digits(comp: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\d+", comp))


def _build_task(
    root_path: Path,
    work_dir: Path,
    work_name: str,
    audio_path: Path,
    *,
    dir_names: dict[Path, set[str]] | None = None,
) -> AudioTask:
    final_srt_path = audio_path.with_suffix(".srt")
    transcribe_srt_path = audio_path.with_name(f"{audio_path.stem}-transcribe.srt")
    translate_srt_path = audio_path.with_name(f"{audio_path.stem}-translate.srt")
    opencc_srt_path = audio_path.with_name(f"{audio_path.stem}-opencc.srt")

    status = "queued"
    action = "process"
    reason: str | None = None
    existing_subtitle_path: Path | None = None

    present = dir_names.get(audio_path.parent) if dir_names is not None else None
    final_exists = (
        (os.path.normcase(final_srt_path.name) in present and final_srt_path.exists())
        if present is not None
        else path_exists(final_srt_path)
    )
    if final_exists:
        status = "skipped"
        action = "skip"
        reason = "existing_srt"
    else:
        existing_subtitle_path = _find_existing_alternate_subtitle(audio_path, present=present)
        if existing_subtitle_path is not None:
            status = "skipped"
            action = "copy_existing_subtitle"
            reason = f"existing_alt_subtitle:{existing_subtitle_path.suffix.lower()}"

    return AudioTask(
        work_name=work_name,
        work_dir=work_dir,
        audio_path=audio_path,
        root_relative_audio_path=audio_path.relative_to(root_path),
        relative_audio_path=audio_path.relative_to(root_path),
        final_srt_path=final_srt_path,
        transcribe_srt_path=transcribe_srt_path,
        translate_srt_path=translate_srt_path,
        opencc_srt_path=opencc_srt_path,
        status=status,
        action=action,
        reason=reason,
        existing_subtitle_path=existing_subtitle_path,
    )


def _is_audio(path: Path) -> bool:
    return path.suffix.lower() in AUDIO_EXTENSIONS


def _find_existing_alternate_subtitle(audio_path: Path, *, present: set[str] | None = None) -> Path | None:
    for suffix in ALTERNATE_SUBTITLE_EXTENSIONS:
        candidate = audio_path.with_suffix(suffix)
        if present is None or os.path.normcase(candidate.name) in present:
            if candidate.exists():
                return candidate
        upper_candidate = audio_path.with_suffix(suffix.upper())
        if present is None or os.path.normcase(upper_candidate.name) in present:
            if upper_candidate.exists():
                return upper_candidate
    return None
