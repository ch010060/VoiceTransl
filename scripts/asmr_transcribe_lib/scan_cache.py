"""Canonical identities reused only inside one synchronous validation phase.

No exists/stat/hash cache and no persistent state. Every phase is thread-local;
membership traversals explicitly start an independent fresh phase.
"""
from contextvars import ContextVar
from functools import wraps
import os
from pathlib import Path

_active = ContextVar("asmr_scan_phase", default=None)
_IS_NT = os.name == "nt"


class _Phase:
    def __init__(self):
        self.canonical: dict[str, Path] = {}
        self.path_keys: dict[str, str] = {}
        self.subtitles = {}
        self.groups = {}
        # Maps normcase(parent_str) -> dict[normcase(name), tuple[actual_name, is_plain_file]] | None
        self.dir_entries: dict[str, dict[str, tuple[str, bool]] | None] = {}


def current_phase():
    return _active.get()


def scan_phase(function=None, *, fresh=False):
    if function is None:
        return lambda target: scan_phase(target, fresh=fresh)

    @wraps(function)
    def scoped(*args, **kwargs):
        if not fresh and _active.get() is not None:
            return function(*args, **kwargs)
        token = _active.set(_Phase())
        try:
            return function(*args, **kwargs)
        finally:
            _active.reset(token)

    return scoped


def _is_simple_leaf(path: Path) -> bool:
    name = path.name
    return (
        path.is_absolute()
        and bool(name)
        and ".." not in path.parts
        and not name.endswith((".", " "))
        and "~" not in name
        and not path.is_reserved()
    )


def _entry_is_plain_file(entry: os.DirEntry) -> bool:
    """True only for an ordinary regular file with no symlink/junction redirection."""
    try:
        if entry.is_symlink():
            return False
        if _IS_NT and hasattr(entry, "is_junction") and entry.is_junction():
            return False
        return entry.is_file(follow_symlinks=False)
    except OSError:
        return False


def _dir_entries(phase: _Phase, parent: Path) -> dict[str, tuple[str, bool]] | None:
    key = os.path.normcase(os.fspath(parent))
    if key not in phase.dir_entries:
        try:
            entries: dict[str, tuple[str, bool]] = {}
            with os.scandir(parent) as it:
                for entry in it:
                    norm = os.path.normcase(entry.name)
                    # If a case-sensitive dir ever collides on normcase, disable shortcut for that name.
                    if norm in entries:
                        entries[norm] = (entry.name, False)
                    else:
                        entries[norm] = (entry.name, _entry_is_plain_file(entry))
            phase.dir_entries[key] = entries
        except OSError:
            phase.dir_entries[key] = None
    return phase.dir_entries[key]


def record_dir_entries(parent: Path, entries: list[os.DirEntry]) -> None:
    """Populate the active phase's directory-entry map from an already-completed scandir pass."""
    phase = _active.get()
    if phase is None:
        return
    key = os.path.normcase(os.fspath(parent))
    if key in phase.dir_entries:
        return
    table: dict[str, tuple[str, bool]] = {}
    for entry in entries:
        norm = os.path.normcase(entry.name)
        if norm in table:
            table[norm] = (entry.name, False)
        else:
            table[norm] = (entry.name, _entry_is_plain_file(entry))
    phase.dir_entries[key] = table


def phase_dir_names(parent: Path) -> list[str] | None:
    """Return actual entry names in parent if inside a scan phase and scandir succeeds."""
    phase = _active.get()
    if phase is None:
        return None
    entries = _dir_entries(phase, parent)
    if entries is None:
        return None
    return [name for name, _plain in entries.values()]


def is_known_missing(path: Path) -> bool:
    """True only when a phase-local scandir of path.parent proved no entry with this name exists."""
    phase = _active.get()
    if phase is None or not _is_simple_leaf(path):
        return False
    entries = _dir_entries(phase, path.parent)
    if entries is None:
        return False
    return os.path.normcase(path.name) not in entries


def path_exists(path: Path) -> bool:
    if is_known_missing(path):
        return False
    return path.exists()


def iter_files_scandir(directory: Path):
    """Recursive os.scandir file walker matching Path.rglob('*') junction behavior with minimal stats."""
    stack = [directory]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                entries = list(it)
        except OSError:
            continue
        record_dir_entries(current, entries)
        subdirs = []
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    subdirs.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=True):
                    yield Path(entry.path), current
            except OSError:
                continue
        stack.extend(reversed(subdirs))


def resolved_path(path: Path) -> Path:
    phase = _active.get()
    if phase is None:
        return path.resolve()
    raw = os.fspath(path)
    cached = phase.canonical.get(raw)
    if cached is not None:
        return cached
    # Directories, symlinks, junctions, and non-simple names always use realpath.
    # For a plain non-reparse regular file or a proven-missing simple leaf,
    # reuse the genuinely resolved parent directory.
    resolved = None
    if _is_simple_leaf(path):
        entries = _dir_entries(phase, path.parent)
        if entries is not None:
            hit = entries.get(os.path.normcase(path.name))
            if hit is None:
                resolved = resolved_path(path.parent) / path.name
            elif hit[1]:
                resolved = resolved_path(path.parent) / hit[0]
        else:
            try:
                path.lstat()
            except FileNotFoundError:
                resolved = resolved_path(path.parent) / path.name
            except OSError:
                pass
    if resolved is None:
        resolved = path.resolve()
    phase.canonical[raw] = resolved
    return resolved


def canonical_key(path: Path) -> str:
    """Phase-cached normalized canonical string key without repeated Path.__str__/normcase."""
    phase = _active.get()
    if phase is None:
        return os.path.normcase(os.fspath(path.resolve()))
    raw = os.fspath(path)
    cached = phase.path_keys.get(raw)
    if cached is not None:
        return cached
    key = os.path.normcase(os.fspath(resolved_path(path)))
    phase.path_keys[raw] = key
    return key


def is_within_resolved(child: Path, root: Path) -> bool:
    """Equivalent to resolved_path(child).is_relative_to(resolved_path(root)) without Path.parents allocation."""
    root_key = canonical_key(root)
    child_key = canonical_key(child)
    if child_key == root_key:
        return True
    prefix = root_key if root_key.endswith(os.sep) else root_key + os.sep
    return child_key.startswith(prefix)
