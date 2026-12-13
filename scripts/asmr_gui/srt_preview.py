"""Lightweight read-only SRT subtitle quick-preview dialog with instant keyword search."""
from __future__ import annotations

from pathlib import Path
from string import Template

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QColor, QDesktopServices, QSyntaxHighlighter, QTextCharFormat
from PyQt6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QVBoxLayout,
)

from scripts.asmr_transcribe_lib.srt_utils import parse_srt_file
from .theme import THEME, action_icon

_MAX_PREVIEW_BYTES = 4 * 1024 * 1024

_STYLE = Template("""
    QDialog { background:$window; }
    QLabel { color:$text; background:transparent; }
    QLabel#muted { color:$muted; font-size:12px; }
    QLabel#count { color:$info; font-family:'Cascadia Mono','Consolas'; font-size:12px; font-weight:600; }
    QPlainTextEdit { background:#0b131c; color:$text; border:1px solid $border; border-radius:6px;
                     font-family:'Microsoft JhengHei UI','Yu Gothic UI','Segoe UI'; font-size:13px; padding:6px; }
""").substitute(THEME)


class _PreviewHighlighter(QSyntaxHighlighter):
    """Highlights SRT cue header lines and active search terms."""

    def __init__(self, document):
        super().__init__(document)
        self._query = ""
        self._header_fmt = QTextCharFormat()
        self._header_fmt.setForeground(QColor("#7d9bb8"))
        self._header_fmt.setFontFamily("Cascadia Mono")
        self._match_fmt = QTextCharFormat()
        self._match_fmt.setBackground(QColor(THEME["primary"]))
        self._match_fmt.setForeground(QColor("#ffffff"))

    def set_query(self, query: str) -> None:
        self._query = query.strip().casefold()
        self.rehighlight()

    def highlightBlock(self, text: str) -> None:
        if text.startswith("#") and "-->" in text:
            self.setFormat(0, len(text), self._header_fmt)
        if not self._query:
            return
        lower = text.casefold()
        start = 0
        qlen = len(self._query)
        while True:
            pos = lower.find(self._query, start)
            if pos < 0:
                break
            self.setFormat(pos, qlen, self._match_fmt)
            start = pos + qlen


def load_srt_preview_entries(path: Path) -> tuple[list[tuple[int, str, str]], str | None]:
    """Parse an SRT file into (index, timestamp, text) entries, falling back to bounded raw text."""
    try:
        size = path.stat().st_size
    except OSError as exc:
        return [], f"無法讀取字幕檔：{exc}"
    if size > _MAX_PREVIEW_BYTES:
        return [], f"字幕檔過大（{size // (1024 * 1024)} MB），請改用外部程式開啟。"
    try:
        blocks = parse_srt_file(path)
        entries = [(b.index, b.timestamp, "\n".join(b.text)) for b in blocks]
        if entries:
            return entries, None
    except Exception:
        pass
    try:
        raw = path.read_text(encoding="utf-8-sig", errors="replace").strip()
    except OSError as exc:
        return [], f"無法讀取字幕檔：{exc}"
    if not raw:
        return [], "字幕檔內容為空。"
    return [(1, "", raw)], None


class SrtPreviewDialog(QDialog):
    """Non-editing SRT viewer for fast spot-checking without leaving the batch GUI."""

    def __init__(self, srt_path: Path, parent=None, *, open_external=None):
        super().__init__(parent)
        self.srt_path = Path(srt_path)
        self._open_external = open_external or (lambda p: QDesktopServices.openUrl(QUrl.fromLocalFile(str(p))))
        self._entries, self._error = load_srt_preview_entries(self.srt_path)
        self.setWindowTitle(f"字幕預覽 — {self.srt_path.name}")
        self.resize(700, 520)
        self.setMinimumSize(520, 360)
        self.setStyleSheet(_STYLE)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        top = QHBoxLayout()
        top.setSpacing(10)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("搜尋字幕關鍵字或時間軸…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.addAction(action_icon("scan"), QLineEdit.ActionPosition.LeadingPosition)
        self.search_edit.textChanged.connect(self._render)
        top.addWidget(self.search_edit, 1)
        self.count_label = QLabel()
        self.count_label.setObjectName("count")
        top.addWidget(self.count_label)
        layout.addLayout(top)

        self.viewer = QPlainTextEdit()
        self.viewer.setReadOnly(True)
        self._highlighter = _PreviewHighlighter(self.viewer.document())
        layout.addWidget(self.viewer, 1)

        bottom = QHBoxLayout()
        path_label = QLabel(str(self.srt_path))
        path_label.setObjectName("muted")
        path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        bottom.addWidget(path_label, 1)
        self.open_external_button = QPushButton("外部開啟")
        self.open_external_button.setIcon(action_icon("file"))
        self.open_external_button.clicked.connect(lambda: self._open_external(self.srt_path))
        bottom.addWidget(self.open_external_button)
        close_btn = QPushButton("關閉")
        close_btn.clicked.connect(self.accept)
        close_btn.setDefault(True)
        bottom.addWidget(close_btn)
        layout.addLayout(bottom)

        self._render()

    def _render(self) -> None:
        if self._error is not None:
            self.count_label.setText("0 句")
            self.viewer.setPlainText(self._error)
            self._highlighter.set_query("")
            return
        query = self.search_edit.text().strip()
        qfold = query.casefold()
        matched = [
            entry for entry in self._entries
            if not qfold or qfold in entry[2].casefold() or qfold in entry[1].casefold()
        ]
        total = len(self._entries)
        self.count_label.setText(f"{len(matched)} / {total} 句" if qfold else f"{total} 句")
        if not matched:
            self.viewer.setPlainText("找不到符合此關鍵字的字幕行。")
        else:
            blocks = [
                f"#{idx} · {ts}\n{text}" if ts else text
                for idx, ts, text in matched
            ]
            self.viewer.setPlainText("\n\n".join(blocks))
        self._highlighter.set_query(query)
