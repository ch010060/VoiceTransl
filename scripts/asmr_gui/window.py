"""Dedicated native ASMR workstation; the controller owns every execution action."""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import re
from urllib.parse import urlsplit, urlunsplit

from PyQt6.QtCore import QByteArray, QEvent, QRectF, QSettings, QSize, Qt, QUrl, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QColor, QDesktopServices, QFont, QKeySequence, QPainter, QPen, QShortcut,
    QSyntaxHighlighter, QTextCharFormat,
)
from PyQt6.QtWidgets import (
    QApplication, QAbstractItemView, QCheckBox, QComboBox, QDialog,
    QFileDialog, QGridLayout, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QPushButton,
    QSizePolicy, QSplitter, QTreeView, QVBoxLayout, QWidget,
)

from scripts.asmr_transcribe_lib.gui_results import read_json, safe_ref
from scripts.asmr_transcribe_lib.scan_cache import is_within_resolved
from scripts.asmr_transcribe_lib.srt_normalization import FALLBACK_WARNING_CODE, WARNING_CODE
from .delegates import ProgressDelegate, StatusBadgeDelegate
from .completion_dialog import CompletionDialog
from .completion_summary import ISSUE_FILTERS
from time import monotonic
from .app_icon import application_icon
from .run_model import format_elapsed
from .settings import SettingsDialog, default_settings
from .srt_preview import SrtPreviewDialog
from .taskbar_progress import TaskbarProgress
from .theme import THEME, action_icon
from .tree_model import ROLE_NODE, WorkFilterProxyModel, WorkTrackModel

_STATES = {
    "IDLE": "等待掃描", "SCANNING": "掃描作品中", "READY": "準備就緒",
    "PREFLIGHT": "執行前檢查", "STARTING": "啟動工作程序", "RUNNING": "批次執行中",
    "STOPPING": "停止與清理中", "RECONCILING": "核對執行結果",
    "FINISHED": "本次批次已結束", "ERROR": "發生錯誤", "CLEANUP_FAILED": "清理失敗，請重試停止",
}


class ElidingLabel(QLabel):
    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(0)

    def setText(self, text):
        super().setText(text)
        self.setToolTip(text)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setPen(self.palette().color(self.foregroundRole()))
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignVCenter,
                         self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, self.width()))


class SummaryMetricsLabel(ElidingLabel):
    """Paints semantic color segments/pills while keeping plain text() intact."""

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self._segments: list[tuple[str, str, bool]] = []

    def set_segments(self, segments: list[tuple[str, str, bool]]) -> None:
        self._segments = list(segments)
        plain = "   ".join(label for label, _, _ in self._segments if label)
        self.setText(plain)
        self.update()

    def paintEvent(self, event):
        if not self._segments:
            return super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        x = 0.0
        max_x = float(self.width())
        h = float(self.height())
        base_font = self.font()
        bold_font = QFont(base_font)
        bold_font.setBold(True)
        for label, tone, emphasized in self._segments:
            if not label or x >= max_x - 8:
                break
            font = bold_font if emphasized else base_font
            painter.setFont(font)
            metrics = painter.fontMetrics()
            if label == "│":
                painter.setPen(QColor(THEME["border"]))
                w = float(metrics.horizontalAdvance(label))
                painter.drawText(QRectF(x, 0, min(w + 2, max_x - x), h), Qt.AlignmentFlag.AlignVCenter, label)
                x += w + 10.0
                continue
            color = QColor(THEME.get(tone, THEME["text"]))
            if emphasized:
                pad_x = 7.0
                pill_w = min(max_x - x, metrics.horizontalAdvance(label) + pad_x * 2)
                pill_h = min(h - 2.0, 20.0)
                top = (h - pill_h) / 2.0
                bg = QColor(color)
                bg.setAlpha(68)
                border = QColor(color)
                border.setAlpha(175)
                painter.setPen(QPen(border, 1.0))
                painter.setBrush(bg)
                painter.drawRoundedRect(QRectF(x, top, pill_w, pill_h), 5.0, 5.0)
                painter.setPen(QColor("#fff0f2") if tone == "error" else color)
                text_w = max(0.0, pill_w - pad_x * 2)
                elided = metrics.elidedText(label, Qt.TextElideMode.ElideRight, int(text_w))
                painter.drawText(QRectF(x + pad_x, top, text_w, pill_h), Qt.AlignmentFlag.AlignVCenter, elided)
                x += pill_w + 10.0
            else:
                avail = max(0.0, max_x - x)
                elided = metrics.elidedText(label, Qt.TextElideMode.ElideRight, int(avail))
                painter.setPen(color)
                painter.drawText(QRectF(x, 0, avail, h), Qt.AlignmentFlag.AlignVCenter, elided)
                x += float(metrics.horizontalAdvance(elided)) + 12.0


class _HealthChip(QWidget):
    """Clickable footer backend status chip with colored indicator dot."""

    clicked = pyqtSignal()

    def __init__(self, label: ElidingLabel, parent=None):
        super().__init__(parent)
        self._clickable = True
        self.dot = QLabel()
        self.dot.setFixedSize(10, 10)
        self.dot.setStyleSheet(f"background:{THEME['warning']};border-radius:5px;")
        self.label = label
        row = QHBoxLayout(self)
        row.setContentsMargins(4, 2, 4, 2)
        row.setSpacing(7)
        row.addWidget(self.dot)
        row.addWidget(self.label, 1)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_tone(self, tone: str) -> None:
        colors = {
            "success": THEME["success"],
            "warning": THEME["warning"],
            "error": THEME["error"],
            "muted": "#667b92",
        }
        self.dot.setStyleSheet(f"background:{colors.get(tone, THEME['muted'])};border-radius:5px;")

    def set_clickable(self, enabled: bool) -> None:
        self._clickable = bool(enabled)
        self.setCursor(Qt.CursorShape.PointingHandCursor if enabled else Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, event):
        if self._clickable and event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)


_LOG_TS_RE = re.compile(r"^\[[^\]]+\]")
_ZERO_COUNT_RE = re.compile(r"(?:失敗|錯誤|警告|停止|未執行|成功)\s*[:：]?\s*0(?!\d)")
_LOG_ERROR_TOKENS = (
    "[失敗摘要]", "錯誤代碼", "失敗", "錯誤", "ERROR", "FAILED",
    "CLEANUP_FAILED", "PLAN_REJECTED", "OUTPUT_NAMESPACE_COLLISION", "UNREACHABLE",
)
_LOG_WARN_TOKENS = (
    "警告", "⚠", "重試", "[問題摘要]", "問題摘要", "中斷", "未完整", "異常退出",
    "使用者停止", "使用者要求停止", "已停止", "原因待核對",
    "轉錄內容高度重複", "已局部重辨識修復", WARNING_CODE, FALLBACK_WARNING_CODE,
    "WARNING", "不存在", "無效",
)
_LOG_SUCCESS_TOKENS = (
    "已完成", "完成翻譯", "完成轉錄", "複製完成", "共用字幕完成", "執行完成", "全部完成", "本次批次已結束", "✓", "成功",
)


def _classify_log_level(text: str) -> str:
    # Strip zero-count summary clauses (e.g. "失敗 0" / "成功 0") so clean summaries are never misclassified.
    cleaned = _ZERO_COUNT_RE.sub("", text)
    if any(token in cleaned for token in _LOG_ERROR_TOKENS):
        return "error"
    if any(token in cleaned for token in _LOG_WARN_TOKENS):
        return "warn"
    if any(token in cleaned for token in _LOG_SUCCESS_TOKENS):
        return "success"
    return "info"


class _LogHighlighter(QSyntaxHighlighter):
    """Non-mutating severity coloring for the read-only log console."""

    def __init__(self, document):
        super().__init__(document)
        self._ts_fmt = QTextCharFormat()
        self._ts_fmt.setForeground(QColor("#6d849c"))
        self._formats = {}
        for level, hex_color in (
            ("error", "#ff8795"),
            ("warn", "#f4c878"),
            ("success", "#72e0b4"),
            ("info", "#b6c9dc"),
        ):
            fmt = QTextCharFormat()
            fmt.setForeground(QColor(hex_color))
            self._formats[level] = fmt

    def highlightBlock(self, text: str) -> None:
        if not text:
            return
        level = _classify_log_level(text)
        self.setFormat(0, len(text), self._formats[level])
        match = _LOG_TS_RE.match(text)
        if match:
            self.setFormat(0, match.end(), self._ts_fmt)


class BatchProgressBar(QWidget):
    """Owner-drawn batch progress bar matching ProgressDelegate without spawning QProgressBar widgets."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._value = 0
        self._maximum = 1
        self._ratio = 0.0
        self._caption = "尚未載入音軌"
        self._tone = "info"
        self.setFixedHeight(22)
        self.setMinimumWidth(140)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def value(self) -> int:
        return self._value

    def maximum(self) -> int:
        return self._maximum

    def ratio(self) -> float:
        return self._ratio

    def format(self) -> str:
        return self._caption

    def set_progress(self, resolved: int, planned: int, tone: str, *,
                     skipped: int = 0, eta: float | None = None, all_skipped: bool = False,
                     active_fraction: float = 0.0) -> None:
        if planned > 0:
            new_val, new_max = min(resolved, planned), planned
            if resolved >= planned:
                new_ratio = 1.0
                pct = 100
            else:
                new_ratio = min(0.99, max(0.0, (resolved + max(0.0, active_fraction)) / planned))
                pct = min(99, int(round(new_ratio * 100)))
            if all_skipped:
                new_cap = f"全部 {planned} 軌已略過 · 100%" if resolved >= planned else f"全部 {planned} 軌已有字幕 · {pct}%"
            else:
                parts = [f"{resolved} / {planned} 軌 · {pct}%"]
                if skipped > 0:
                    parts.append(f"略過 {skipped}")
                if eta is not None:
                    parts.append(f"剩餘約 {format_elapsed(eta)}")
                new_cap = " · ".join(parts)
        else:
            new_val, new_max, new_ratio, new_cap = 0, 1, 0.0, "尚未載入音軌"
        if (new_val, new_max, new_ratio, new_cap, tone) != (self._value, self._maximum, self._ratio, self._caption, self._tone):
            self._value, self._maximum, self._ratio, self._caption, self._tone = new_val, new_max, new_ratio, new_cap, tone
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QPen(QColor("#354e68"), 1))
        painter.setBrush(QColor("#101c28"))
        painter.drawRoundedRect(rect, 5, 5)
        ratio = self._ratio
        color = QColor(THEME.get(self._tone, THEME["info"]))
        if ratio > 0:
            fill = QRectF(rect)
            fill.setWidth(max(6.0, rect.width() * min(1.0, ratio)))
            tint = QColor(color)
            tint.setAlpha(120)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(tint)
            painter.drawRoundedRect(fill, 5, 5)
            accent = QRectF(fill.left() + 1, fill.bottom() - 2.0, max(2.0, fill.width() - 2), 2.0)
            painter.setBrush(color)
            painter.drawRoundedRect(accent, 1, 1)
        painter.setPen(QColor("#edf4fc"))
        font = painter.font()
        font.setBold(True)
        font.setPointSize(max(8, font.pointSize() - 1))
        painter.setFont(font)
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._caption)


class TitleBar(QWidget):
    """Qt 6.12 system operations preserve native snap, maximize and restore state."""
    def __init__(self, window):
        super().__init__(window)
        self.window_owner = window
        self.setObjectName("titlebar")
        self.setFixedHeight(44)
        row = QHBoxLayout(self)
        row.setContentsMargins(16, 0, 16, 0)
        row.setSpacing(9)
        for name, color, callback in (
            ("關閉", "#ff635b", window.close),
            ("最小化", "#ffbd44", window.showMinimized),
            ("最大化／還原", "#00c84a", window.toggle_maximized),
        ):
            dot = QPushButton()
            dot.setObjectName("windowDot")
            dot.setFixedSize(14, 14)
            dot.setToolTip(name)
            dot.setAccessibleName(name)
            dot.setStyleSheet(f"QPushButton#windowDot {{background:{color};}} QPushButton#windowDot:hover {{border:1px solid white;}}")
            dot.clicked.connect(callback)
            row.addWidget(dot)
        row.addSpacing(8)
        app_icon = QLabel()
        app_icon.setPixmap(application_icon().pixmap(20, 20))
        app_icon.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        row.addWidget(app_icon)
        title = QLabel("VoiceTransl ASMR 批次轉錄")
        title.setObjectName("appTitle")
        title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        row.addWidget(title)
        row.addStretch()
        self.backend_badge = QLabel("Native CT2 · Sakura Qwen3")
        self.backend_badge.setObjectName("titleBadge")
        self.backend_badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hint = self.backend_badge
        row.addWidget(self.backend_badge)

    def set_backend_badge(self, text: str) -> None:
        self.backend_badge.setText(text)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            handle = self.window_owner.windowHandle()
            if handle:
                handle.startSystemMove()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.window_owner.toggle_maximized()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


_SETTINGS_SCHEMA_VERSION = 3


def _migrate_saved_settings(saved: dict, version: int) -> tuple[dict, bool]:
    """Upgrade legacy pre-optimization GUI defaults once without overriding explicit v2 choices."""
    migrated = dict(saved)
    changed = version < _SETTINGS_SCHEMA_VERSION
    if version < 2:
        if migrated.get("transcribe_backend") == "xxl":
            migrated["transcribe_backend"] = "native"
        if migrated.get("parallel") == 5:
            migrated["parallel"] = 7
    if version < 3:
        from scripts.asmr_transcribe_lib.cli import DEFAULT_TRANSLATE_API, DEFAULT_TRANSLATE_MODEL
        from scripts.asmr_transcribe_lib.openai_compatible import SAKURA_QWEN3_CHUNK_SIZE, SAKURA_QWEN3_MODEL
        if (migrated.get("translate_api", DEFAULT_TRANSLATE_API) == DEFAULT_TRANSLATE_API
                and migrated.get("translate_model") == DEFAULT_TRANSLATE_MODEL):
            migrated["translate_model"] = SAKURA_QWEN3_MODEL
            if migrated.get("translate_chunk_size") == 20:
                migrated["translate_chunk_size"] = SAKURA_QWEN3_CHUNK_SIZE
    return migrated, changed


class BatchWindow(QMainWindow):
    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.preferences = QSettings("VoiceTransl", "ASMRBatchGUI")
        if not controller.settings and controller.safe_to_edit:
            try:
                saved = json.loads(self.preferences.value("batch/settings", "{}"))
                if isinstance(saved, dict) and saved:
                    try:
                        version = int(self.preferences.value("batch/settings_version", 0) or 0)
                    except (TypeError, ValueError):
                        version = 0
                    saved, migrated = _migrate_saved_settings(saved, version)
                    if controller.apply_settings(saved, mode=controller.mode, limit=controller.limit) and migrated:
                        self.preferences.setValue("batch/settings", json.dumps(saved, ensure_ascii=False))
                        self.preferences.setValue("batch/settings_version", _SETTINGS_SCHEMA_VERSION)
            except (TypeError, ValueError):
                pass
        self._close_authorized = False
        self._toolbar_rows = 0
        self._startup_root = str(controller.root or self.preferences.value("last_input_root", "") or "")
        self.setWindowTitle("VoiceTransl ASMR 批次轉錄")
        self.setWindowIcon(application_icon())
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.FramelessWindowHint)
        self.setAcceptDrops(True)
        self.setMinimumSize(980, 600)
        self.resize(1220, 840)
        surface = QWidget()
        surface.setObjectName("surface")
        self.setCentralWidget(surface)
        outer = QVBoxLayout(surface)
        outer.setContentsMargins(5, 5, 5, 5)
        outer.setSpacing(0)
        self.title_bar = TitleBar(self)
        self._title_bar = self.title_bar
        outer.addWidget(self.title_bar)
        body = QWidget()
        content = QVBoxLayout(body)
        content.setContentsMargins(14, 12, 14, 10)
        content.setSpacing(10)
        outer.addWidget(body, 1)
        root_row = QHBoxLayout()
        root_row.setSpacing(10)
        root_row.addWidget(QLabel("資料庫目錄："))
        self.root_edit = QLineEdit(self._startup_root)
        self.root_edit.setPlaceholderText("選擇 ASMR 作品根目錄")
        self.root_edit.setClearButtonEnabled(True)
        self.root_edit.setMinimumWidth(0)
        self.root_edit.editingFinished.connect(self._root_edited)
        root_row.addWidget(self.root_edit, 1)
        self.browse_button = QPushButton()
        self.browse_button.setIcon(action_icon("folder"))
        self.browse_button.setToolTip("選擇資料庫根目錄")
        self.browse_button.setAccessibleName("選擇資料庫根目錄")
        self.browse_button.setFixedWidth(48)
        self.browse_button.clicked.connect(self._browse)
        root_row.addWidget(self.browse_button)
        content.addLayout(root_row)
        self.toolbar = QWidget()
        self.toolbar_layout = QGridLayout(self.toolbar)
        self.toolbar_layout.setContentsMargins(0, 0, 0, 0)
        self.toolbar_layout.setHorizontalSpacing(8)
        self.toolbar_layout.setVerticalSpacing(7)
        self.toolbar_buttons = []
        for attr, text, icon, action in (
            ("scan_button", "掃描作品", "scan", self._scan),
            ("start_button", "開始批次", "play", self._start),
            ("stop_button", "停止所有任務", "stop", controller.stop),
            ("clear_button", "清空清單", "clear", controller.clear),
            ("settings_button", "批次設定", "settings", self._settings),
            ("backend_button", "後端檢查", "backend", controller.check_backends),
            ("output_button", "開啟輸出目錄", "folder", self._open_output),
        ):
            button = QPushButton(text)
            button.setIcon(action_icon(icon, "#ffffff" if attr == "start_button" else "#9fc8fa"))
            button.setIconSize(QSize(18, 18))
            button.setToolTip(text)
            button.setMinimumWidth(0)
            button.clicked.connect(action)
            setattr(self, attr, button)
            self.toolbar_buttons.append(button)
        self.start_button.setObjectName("start")
        self.stop_button.setObjectName("stop")
        content.addWidget(self.toolbar)
        summary = QWidget()
        summary.setObjectName("summary")
        summary.setFixedHeight(74)
        summary_box = QVBoxLayout(summary)
        summary_box.setContentsMargins(13, 8, 13, 8)
        summary_box.setSpacing(6)
        summary_top = QHBoxLayout()
        summary_top.setSpacing(12)
        summary_icon = QLabel()
        summary_icon.setPixmap(action_icon("file").pixmap(20, 20))
        summary_top.addWidget(summary_icon)
        self.state_label = QLabel()
        self.state_label.setObjectName("summaryState")
        summary_top.addWidget(self.state_label)
        self.batch_progress = BatchProgressBar()
        self.batch_progress.setObjectName("batchProgress")
        summary_top.addWidget(self.batch_progress, 1)
        self.jump_active_button = QPushButton("跳至執行中")
        self.jump_active_button.setToolTip("捲動並展開目前正在處理的作品與音軌")
        self.jump_active_button.setStyleSheet("padding:2px 8px;min-height:17px;")
        self.jump_active_button.clicked.connect(self._jump_to_active)
        self.jump_active_button.setVisible(False)
        summary_top.addWidget(self.jump_active_button)
        self.batch_elapsed_label = QLabel("耗時 —")
        self.batch_elapsed_label.setObjectName("muted")
        self.batch_elapsed_label.setStyleSheet("font-family:'Cascadia Mono','Consolas';font-size:12px;")
        self.batch_elapsed_label.setMinimumWidth(82)
        self.batch_elapsed_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        summary_top.addWidget(self.batch_elapsed_label)
        summary_box.addLayout(summary_top)
        self.summary_label = SummaryMetricsLabel()
        self.summary_label.setObjectName("summaryNumbers")
        summary_box.addWidget(self.summary_label)
        content.addWidget(summary)
        filters = QHBoxLayout()
        filters.setSpacing(6)
        self.search_edit = QLineEdit()
        self.search_edit.setObjectName("search_input")
        self.search_edit.setPlaceholderText("搜尋作品或 Track（作品標題、檔名、RJ 編號…）")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.addAction(action_icon("scan"), QLineEdit.ActionPosition.LeadingPosition)
        filters.addWidget(self.search_edit, 1)
        filters.addWidget(QLabel("顯示："))
        self.filter_combo = QComboBox()
        self.filter_combo.setMinimumWidth(128)
        for label, code in (("全部作品", "all"), ("待處理", "pending"), ("已選作品", "selected"),
                            ("執行中", "active"), ("有失敗", "failed"), ("已結束", "finished"),
                            ("有問題", "issues"), ("有警告", "warnings"), ("未完成", "unfinished")):
            self.filter_combo.addItem(label, code)
        filters.addWidget(self.filter_combo)
        self.selection_label = QLabel()
        self.selection_label.setObjectName("muted")
        self.selection_label.setStyleSheet("font-family:'Cascadia Mono','Consolas';font-size:12px;")
        filters.addWidget(self.selection_label)
        for attr, text, tip, callback in (
            ("select_all_button", "全選", "勾選全部可執行作品", lambda: self._select_all_works(True)),
            ("select_pending_button", "僅選待處理", "只勾選仍有未完成音軌的作品", self._select_pending_works),
            ("select_failed_button", "僅選失敗", "只勾選本次含失敗音軌的作品以利重試", self._select_failed_works),
            ("deselect_all_button", "全不選", "取消勾選全部作品", lambda: self._select_all_works(False)),
            ("expand_all_button", "展開", "展開所有可見作品", lambda: self._set_all_expanded(True)),
            ("collapse_all_button", "收合", "收合所有作品", lambda: self._set_all_expanded(False)),
        ):
            btn = QPushButton(text)
            btn.setToolTip(tip)
            btn.setStyleSheet("padding:3px 7px;min-height:17px;")
            btn.clicked.connect(callback)
            setattr(self, attr, btn)
            filters.addWidget(btn)
        self.select_failed_button.setVisible(False)
        content.addLayout(filters)
        self.tree = QTreeView()
        self.tree.setObjectName("work_tree")
        self.tree.setUniformRowHeights(True)
        self.tree.setAlternatingRowColors(True)
        self.tree.setAnimated(False)
        self.tree.setSortingEnabled(False)
        self.tree.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.tree.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tree.setIndentation(23)
        self.tree.setMinimumHeight(140)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._show_tree_context_menu)
        self.tree.doubleClicked.connect(self._on_tree_double_clicked)
        self.tree_model = WorkTrackModel(controller.run_model, self)
        self.proxy = WorkFilterProxyModel(self)
        self.proxy.setSourceModel(self.tree_model)
        self.tree.setModel(self.proxy)
        self._expansion_root = controller.run_model.plan.root_id if controller.run_model.plan else None
        self._expanded_work_ids = set()
        self._restoring_expansion = False
        self.tree.expanded.connect(lambda index: self._remember_expansion(index, True))
        self.tree.collapsed.connect(lambda index: self._remember_expansion(index, False))
        self.tree_model.modelReset.connect(self._restore_work_expansion)
        self._status_delegate = StatusBadgeDelegate(self.tree)
        self._progress_delegate = ProgressDelegate(self.tree)
        self.tree.setItemDelegateForColumn(1, self._status_delegate)
        self.tree.setItemDelegateForColumn(2, self._progress_delegate)
        self._empty_overlay = QWidget(self.tree.viewport())
        self._empty_overlay.setObjectName("emptyOverlay")
        self._empty_overlay.setStyleSheet("background:transparent;")
        empty_box = QVBoxLayout(self._empty_overlay)
        empty_box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_box.setSpacing(6)
        self._empty_icon = QLabel()
        self._empty_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_box.addWidget(self._empty_icon)
        self._empty_title = QLabel()
        self._empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_title.setStyleSheet("font-size:14px;font-weight:600;color:#dce7f3;")
        empty_box.addWidget(self._empty_title)
        self._empty_subtitle = QLabel()
        self._empty_subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_subtitle.setObjectName("muted")
        empty_box.addWidget(self._empty_subtitle)
        self.empty_reset_button = QPushButton("重設搜尋與篩選")
        self.empty_reset_button.setFixedWidth(148)
        self.empty_reset_button.clicked.connect(self._reset_view_filters)
        empty_box.addWidget(self.empty_reset_button, 0, Qt.AlignmentFlag.AlignCenter)
        self._empty_overlay.hide()
        self.tree.viewport().installEventFilter(self)
        self._busy_timer = QTimer(self)
        self._busy_timer.setInterval(120)
        self._busy_timer.timeout.connect(self._tick_busy_stripes)
        header = self.tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column, width in ((1, 205), (2, 225), (3, 112)):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Interactive)
            header.resizeSection(column, width)
        header.setMinimumSectionSize(78)
        self.search_edit.textChanged.connect(self._search_changed)
        self.filter_combo.currentIndexChanged.connect(self._filter_changed)
        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(self.tree)
        self.log_panel = QWidget()
        log_layout = QVBoxLayout(self.log_panel)
        log_layout.setContentsMargins(0, 0, 0, 0)
        log_layout.setSpacing(0)
        log_header = QWidget()
        log_header.setObjectName("logHeader")
        log_header.setFixedHeight(37)
        log_row = QHBoxLayout(log_header)
        log_row.setContentsMargins(8, 0, 9, 0)
        log_row.setSpacing(8)
        self.log_toggle = QPushButton("執行日誌")
        self.log_toggle.setCheckable(True)
        self.log_toggle.setChecked(self.preferences.value("logs/visible", True, type=bool))
        self.log_toggle.setStyleSheet("border:0;background:transparent;text-align:left;")
        self.log_toggle.clicked.connect(self._toggle_logs)
        log_row.addWidget(self.log_toggle)
        self.log_error_badge = QLabel()
        self.log_error_badge.setObjectName("logCounterError")
        self.log_error_badge.hide()
        log_row.addWidget(self.log_error_badge)
        self.log_warn_badge = QLabel()
        self.log_warn_badge.setObjectName("logCounterWarn")
        self.log_warn_badge.hide()
        log_row.addWidget(self.log_warn_badge)
        log_row.addStretch()
        self.log_issues_only = QCheckBox("只看警告／錯誤")
        self.log_issues_only.setChecked(False)
        self.log_issues_only.toggled.connect(self._refresh_log_view)
        log_row.addWidget(self.log_issues_only)
        self.notify_completion = QCheckBox("批次結束時顯示完成通知")
        self.notify_completion.setChecked(self.preferences.value("notifications/completed", True, type=bool))
        self.notify_completion.toggled.connect(lambda checked: self.preferences.setValue("notifications/completed", checked))
        log_row.addWidget(self.notify_completion)
        self.follow_log = QCheckBox("自動捲動")
        self.follow_log.setChecked(True)
        log_row.addWidget(self.follow_log)
        self.log_clear_button = QPushButton("清空顯示")
        self.log_clear_button.setToolTip("只清空畫面顯示，不刪除磁碟上的完整執行日誌")
        self.log_clear_button.setStyleSheet("padding:3px 8px;min-height:17px;")
        self.log_clear_button.clicked.connect(self._clear_log_display)
        log_row.addWidget(self.log_clear_button)
        self.journal_button = QPushButton("開啟完整日誌")
        self.journal_button.setToolTip("完整診斷日誌（事件紀錄保留於執行目錄）")
        self.journal_button.setIcon(action_icon("file"))
        self.journal_button.setStyleSheet("padding:3px 8px;min-height:17px;")
        self.journal_button.clicked.connect(self._open_journal)
        log_row.addWidget(self.journal_button)
        log_layout.addWidget(log_header)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(1500)
        self.log_view.setMinimumHeight(65)
        self._log_highlighter = _LogHighlighter(self.log_view.document())
        self._log_entries: deque[tuple[str, str]] = deque(maxlen=1500)
        log_layout.addWidget(self.log_view, 1)
        self.splitter.addWidget(self.log_panel)
        self.splitter.setStretchFactor(0, 5)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([480, 145])
        content.addWidget(self.splitter, 1)
        footer = QWidget()
        footer.setObjectName("backendbar")
        footer.setFixedHeight(48)
        footer_row = QHBoxLayout(footer)
        footer_row.setContentsMargins(14, 6, 14, 6)
        footer_row.setSpacing(14)
        self.asr_label = ElidingLabel()
        self.translation_label = ElidingLabel()
        self.asr_chip = _HealthChip(self.asr_label)
        self.translation_chip = _HealthChip(self.translation_label)
        self.asr_dot = self.asr_chip.dot
        self.translation_dot = self.translation_chip.dot
        self.asr_chip.clicked.connect(self._recheck_backends)
        self.translation_chip.clicked.connect(self._recheck_backends)
        footer_row.addWidget(self.asr_chip, 1)
        footer_row.addWidget(self._separator())
        footer_row.addWidget(self.translation_chip, 1)
        footer_row.addWidget(self._separator())
        self.execution_label = QLabel()
        self.execution_label.setObjectName("muted")
        footer_row.addWidget(self.execution_label)
        outer.addWidget(footer)
        self._batch_started = None
        self._pending_notice = None
        self._taskbar = TaskbarProgress()
        self._shortcuts = [
            QShortcut(QKeySequence("Ctrl+F"), self, activated=self._focus_search),
            QShortcut(QKeySequence("Escape"), self, activated=self._clear_search_shortcut),
            QShortcut(QKeySequence("F5"), self, activated=self._scan_shortcut),
        ]
        controller.completed.connect(self._completed)
        controller.state_changed.connect(self._batch_state)
        controller.state_changed.connect(self._sync)
        controller.catalog_changed.connect(self._catalog_changed)
        controller.backend_changed.connect(self._backend)
        controller.log_message.connect(self._append_log)
        controller.settings_changed.connect(self._settings_changed)
        controller.close_ready.connect(self._safe_close)
        controller.run_model.changed.connect(self._sync)
        controller.run_model.selection_changed.connect(self._sync)
        self.tree_model._timer.timeout.connect(self._refresh_batch_elapsed)
        self._settings_changed()
        self._sync()
        self._restore_window_state()
        self._toggle_logs(startup=True)
        self._layout_toolbar()
        QApplication.instance().installEventFilter(self)
        QTimer.singleShot(0, self._startup_scan)

    def _restore_window_state(self):
        geometry = self.preferences.value("window/geometry")
        if isinstance(geometry, QByteArray) and not geometry.isEmpty():
            self.restoreGeometry(geometry)
        raw_columns = self.preferences.value("window/tree_columns")
        try:
            columns = json.loads(raw_columns) if isinstance(raw_columns, str) else raw_columns
        except (TypeError, ValueError):
            columns = None
        if isinstance(columns, (list, tuple)) and len(columns) == 3:
            header = self.tree.header()
            for col, raw in zip((1, 2, 3), columns):
                try:
                    width = int(raw)
                except (TypeError, ValueError):
                    continue
                if 78 <= width <= 600:
                    header.resizeSection(col, width)
        raw_splitter = self.preferences.value("window/splitter_sizes")
        try:
            splitter_sizes = json.loads(raw_splitter) if isinstance(raw_splitter, str) else raw_splitter
        except (TypeError, ValueError):
            splitter_sizes = None
        if isinstance(splitter_sizes, (list, tuple)) and len(splitter_sizes) == 2:
            try:
                top_h, bot_h = int(splitter_sizes[0]), int(splitter_sizes[1])
            except (TypeError, ValueError):
                top_h, bot_h = 0, 0
            if top_h >= 140 and bot_h >= 65:
                self._expanded_log_sizes = [top_h, bot_h]
                if self.log_toggle.isChecked():
                    self.splitter.setSizes(self._expanded_log_sizes)

    def _save_window_state(self):
        self.preferences.setValue("window/geometry", self.saveGeometry())
        header = self.tree.header()
        self.preferences.setValue("window/tree_columns", json.dumps([header.sectionSize(col) for col in (1, 2, 3)]))
        sizes = self.splitter.sizes() if self.log_toggle.isChecked() else getattr(self, "_expanded_log_sizes", None)
        if sizes and len(sizes) == 2 and sizes[0] >= 140 and sizes[1] >= 65:
            self.preferences.setValue("window/splitter_sizes", json.dumps([int(sizes[0]), int(sizes[1])]))

    @staticmethod
    def _dropped_directory(event) -> str | None:
        mime = event.mimeData()
        if mime is None or not mime.hasUrls():
            return None
        for url in mime.urls():
            if url.isLocalFile():
                candidate = Path(url.toLocalFile())
                if candidate.is_dir():
                    return str(candidate)
        return None

    def dragEnterEvent(self, event):
        if self.controller.safe_to_edit and self._dropped_directory(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        if not self.controller.safe_to_edit:
            event.ignore()
            return
        folder = self._dropped_directory(event)
        if folder:
            event.acceptProposedAction()
            self._set_root_and_scan(folder)
        else:
            event.ignore()

    def _separator(self):
        label = QLabel()
        label.setFixedWidth(1)
        label.setStyleSheet(f"background:{THEME['border']};")
        return label

    def _layout_toolbar(self):
        required = sum(button.sizeHint().width() for button in self.toolbar_buttons) + 8 * len(self.toolbar_buttons) + 16
        rows = 2 if required > self.toolbar.width() else 1
        if rows == self._toolbar_rows:
            return
        self._toolbar_rows = rows
        for index in range(9):
            self.toolbar_layout.setColumnStretch(index, 0)
        for button in self.toolbar_buttons:
            self.toolbar_layout.removeWidget(button)
        primary_count = 3
        if rows == 1:
            for index, button in enumerate(self.toolbar_buttons):
                column = index if index < primary_count else index + 1
                self.toolbar_layout.addWidget(button, 0, column)
            self.toolbar_layout.setColumnStretch(primary_count, 1)
        else:
            for index, button in enumerate(self.toolbar_buttons):
                row, column = (0, index) if index < primary_count else (1, index - primary_count)
                self.toolbar_layout.addWidget(button, row, column)
            self.toolbar_layout.setColumnStretch(max(primary_count, len(self.toolbar_buttons) - primary_count), 1)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "toolbar"):
            self._layout_toolbar()

    def toggle_maximized(self):
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()

    def eventFilter(self, watched, event):
        if watched is self.toolbar and event.type() == QEvent.Type.Resize:
            self._layout_toolbar()
        if watched is self.tree.viewport() and event.type() == QEvent.Type.Resize:
            self._empty_overlay.setGeometry(self.tree.viewport().rect())
        if (isinstance(watched, QWidget) and watched.window() is self
                and event.type() == QEvent.Type.MouseButtonPress
                and event.button() == Qt.MouseButton.LeftButton and not self.isMaximized()):
            point = self.mapFromGlobal(event.globalPosition().toPoint())
            edges = Qt.Edge(0)
            if point.x() < 6:
                edges |= Qt.Edge.LeftEdge
            elif point.x() >= self.width() - 6:
                edges |= Qt.Edge.RightEdge
            if point.y() < 6:
                edges |= Qt.Edge.TopEdge
            elif point.y() >= self.height() - 6:
                edges |= Qt.Edge.BottomEdge
            if edges and self.windowHandle():
                return self.windowHandle().startSystemResize(edges)
        return super().eventFilter(watched, event)

    def _startup_scan(self):
        if not self.controller.safe_to_edit or self.controller.run_model.plan is not None:
            return
        root = self._startup_root.strip()
        if root and Path(root).is_dir():
            if self.controller.set_root(root):
                self.preferences.setValue("last_input_root", root)
                self.controller.scan()
        elif root:
            self._append_log("上次資料庫目錄不存在，請重新選擇：" + root)

    def _set_root_and_scan(self, root):
        root = str(root).strip()
        if not self.controller.safe_to_edit:
            self.root_edit.setText(str(self.controller.root or ""))
            return False
        if not root or not Path(root).is_dir():
            self._append_log("資料庫目錄不存在或無效：" + root)
            return False
        changed = Path(root).resolve() != Path(self.controller.root).resolve() if self.controller.root else True
        if not self.controller.set_root(root):
            return False
        self.preferences.setValue("last_input_root", root)
        self.root_edit.setText(root)
        if changed or self.controller.run_model.plan is None:
            return self.controller.scan()
        return True

    def _root_edited(self):
        candidate = self.root_edit.text().strip()
        if not candidate:
            self._append_log("請先選擇有效的 ASMR 作品目錄。")
            return False
        if candidate != self.controller.root:
            return self._set_root_and_scan(candidate)
        return Path(candidate).is_dir()

    def _browse(self):
        path = QFileDialog.getExistingDirectory(self, "選擇 ASMR 作品根目錄", self.root_edit.text())
        if path:
            self._set_root_and_scan(path)

    def _scan(self):
        candidate = self.root_edit.text().strip()
        if not candidate:
            self._append_log("請先選擇有效的 ASMR 作品目錄。")
        elif candidate != self.controller.root:
            self._set_root_and_scan(candidate)
        else:
            self.controller.scan()

    def _start(self):
        if self._root_edited():
            self.controller.start()

    def _settings(self):
        if not self.controller.safe_to_edit:
            return
        dialog = SettingsDialog(self.controller.settings, self.controller.mode, self.controller.limit, self)
        if dialog.exec() == QDialog.DialogCode.Accepted and self.controller.safe_to_edit:
            values, mode, limit = dialog.values()
            if self.controller.apply_settings(values, mode=mode, limit=limit):
                self.preferences.setValue("batch/settings", json.dumps(values, ensure_ascii=False))
                self.preferences.setValue("batch/settings_version", _SETTINGS_SCHEMA_VERSION)

    def _settings_changed(self):
        self._footer_settings = default_settings()
        self._footer_settings.update(self.controller.settings)
        backend_key = str(self._footer_settings.get("transcribe_backend", "native")).lower()
        backend_name = {"native": "Native CT2", "xxl": "XXL", "kotoba": "Kotoba"}.get(backend_key, backend_key.upper())
        if self.controller.mode == "transcribe_only":
            badge = f"{backend_name} · 僅轉錄"
        else:
            model = str(self._footer_settings.get("translate_model", ""))
            trans_name = "Sakura Qwen3" if "qwen3" in model.lower() else ("Sakura" if "sakura" in model.lower() else "LLM")
            badge = f"{backend_name} · {trans_name}"
        self.title_bar.set_backend_badge(badge)
        self._backend(self.controller.last_backend)
        self._sync()

    def _batch_state(self, state):
        if state in {"PREFLIGHT", "SCANNING", "IDLE"}:
            self._pending_notice = None
            if self.filter_combo.currentData() in ISSUE_FILTERS:
                self.filter_combo.setCurrentIndex(0)
        if state == "PREFLIGHT":
            self._batch_started = monotonic()

    def _completed(self, result):
        model = self.controller.run_model
        if (not self.controller.safe_to_edit or not self.notify_completion.isChecked()
                or not model.completion or result.get("run_id") != model.run_id):
            return
        elapsed = monotonic() - self._batch_started if self._batch_started is not None else model.batch_elapsed()
        self._pending_notice = (model.completion, elapsed)
        if self.isMinimized():
            QApplication.alert(self)
        else:
            self._show_notice()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange and not self.isMinimized():
            QTimer.singleShot(0, self._show_notice)

    def _show_notice(self):
        notice, self._pending_notice = self._pending_notice, None
        if not notice or not self.controller.safe_to_edit or notice[0] is not self.controller.run_model.completion:
            return
        dialog = CompletionDialog(*notice, self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.accepted.connect(lambda: self._locate_issues(dialog.filter_code))
        dialog.open()

    def _locate_issues(self, code):
        self.search_edit.clear()
        self.filter_combo.setCurrentIndex(self.filter_combo.findData(code))
        self._restore_work_expansion()
        for key in self.controller.run_model.completion.targets[code]:
            index = self.proxy.mapFromSource(self.tree_model.index_for_id(key))
            if index.isValid():
                self.tree.setCurrentIndex(index)
                self.tree.scrollTo(index, QAbstractItemView.ScrollHint.PositionAtCenter)
                break

    def _catalog_changed(self):
        self.root_edit.setText(str(self.controller.root or ""))
        self._sync()

    def _remember_expansion(self, index, expanded):
        if self._restoring_expansion or self.search_edit.text().strip() or self.filter_combo.currentData() in ISSUE_FILTERS:
            return
        node = index.data(ROLE_NODE)
        if node and node["kind"] == "work":
            if expanded:
                self._expanded_work_ids.add(node["id"])
            else:
                self._expanded_work_ids.discard(node["id"])

    def _restore_work_expansion(self):
        plan = self.controller.run_model.plan
        if plan is None:
            return
        if self._expansion_root != plan.root_id:
            self._expansion_root = plan.root_id
            self._expanded_work_ids.clear()
        self._expanded_work_ids.intersection_update(work.work_id for work in plan.works)
        previous = self._restoring_expansion
        self._restoring_expansion = True
        try:
            query = self.search_edit.text().strip().casefold()
            for row in range(self.proxy.rowCount()):
                index = self.proxy.index(row, 0)
                node = index.data(ROLE_NODE)
                source = self.proxy.mapToSource(index)
                reveal = bool(query) and any(
                    query in str(self.tree_model.index(child, 0, source).data()).casefold()
                    for child in range(self.tree_model.rowCount(source)))
                self.tree.setExpanded(index, node["id"] in self._expanded_work_ids or reveal
                                      or self.filter_combo.currentData() in ISSUE_FILTERS)
        finally:
            self._restoring_expansion = previous

    def _refresh_expansion_controls(self):
        has_visible_works = self.proxy.rowCount() > 0
        self.expand_all_button.setEnabled(has_visible_works)
        self.collapse_all_button.setEnabled(has_visible_works)
        self._update_empty_overlay()

    def _reset_view_filters(self):
        self.search_edit.clear()
        self.filter_combo.setCurrentIndex(0)

    def _update_empty_overlay(self):
        visible_rows = self.proxy.rowCount()
        if visible_rows > 0:
            self._empty_overlay.hide()
            return
        self._empty_overlay.setGeometry(self.tree.viewport().rect())
        total_works = self.tree_model.rowCount()
        if total_works == 0:
            self._empty_icon.setPixmap(action_icon("folder", "#85c9ff").pixmap(34, 34))
            self._empty_title.setText("拖放 ASMR 作品資料夾到此處")
            self._empty_subtitle.setText("或點選上方「掃描作品」以載入資料庫目錄")
            self.empty_reset_button.setVisible(False)
        else:
            self._empty_icon.setPixmap(action_icon("scan", "#f0bd70").pixmap(34, 34))
            self._empty_title.setText("沒有符合目前搜尋或篩選條件的作品")
            self._empty_subtitle.setText("可清除關鍵字或切回「全部作品」以檢視所有項目")
            self.empty_reset_button.setVisible(True)
        self._empty_overlay.show()
        self._empty_overlay.raise_()

    def _has_busy_indeterminate(self) -> bool:
        model = self.controller.run_model
        for track_id in model.active_track_ids:
            state = model.tracks.get(track_id)
            if (state is not None and state.status == "running" and state.ratio is None
                    and state.stage not in {"waiting_asr", "waiting_dependency"}):
                return True
        return False

    def _sync_busy_timer(self) -> None:
        if self._has_busy_indeterminate():
            if not self._busy_timer.isActive():
                self._busy_timer.start()
        elif self._busy_timer.isActive():
            self._busy_timer.stop()

    def _tick_busy_stripes(self) -> None:
        if not self._has_busy_indeterminate():
            self._busy_timer.stop()
            return
        self._progress_delegate.stripe_offset = (self._progress_delegate.stripe_offset + 2) % 16
        self.tree.viewport().update()

    def _search_changed(self, query):
        self._restoring_expansion = True
        try:
            self.proxy.set_query(query)
            self._restore_work_expansion()
        finally:
            self._restoring_expansion = False
        self._refresh_expansion_controls()

    def _filter_changed(self):
        self._restoring_expansion = True
        try:
            self.proxy.set_status_filter(self.filter_combo.currentData())
            self._restore_work_expansion()
        finally:
            self._restoring_expansion = False
        self._refresh_expansion_controls()

    def _sync(self, *args):
        state = self.controller.state
        summary = self.controller.run_model.summary()
        selected = summary.get("selected_works", 0)
        total = summary.get("total_works", 0)
        planned = summary.get("planned", 0)
        resolved = summary.get("resolved", 0)
        failed = summary.get("failed", 0)
        settings = self._footer_settings
        mode = "僅轉錄" if self.controller.mode == "transcribe_only" else "完整處理"
        stages = self.controller.run_model.active_stage_counts()
        active_total = sum(stages.values())
        if active_total > 0:
            parts = []
            if stages["asr"]:
                parts.append(f"ASR {stages['asr']}")
            if stages["translation"]:
                parts.append(f"翻譯 {stages['translation']}")
            if stages["waiting"]:
                parts.append(f"等待 {stages['waiting']}")
            if stages["other"]:
                parts.append(f"其他 {stages['other']}")
            self.execution_label.setText(f"執行中：{' · '.join(parts)} | {mode}")
        else:
            self.execution_label.setText(
                f"設定：最多 {settings['parallel']} 工作 / {settings['transcribe_parallel']} ASR | 模式：{mode}")
        self.execution_label.setToolTip(
            f"設定上限：{settings['parallel']} 個工作、{settings['transcribe_parallel']} 個 ASR\n"
            f"目前執行中：{summary.get('active_works', 0)} 個工作（ASR {stages['asr']}、翻譯 {stages['translation']}、等待 {stages['waiting']}）\n"
            f"模式：{mode}。設定上限不代表實際活躍任務數。")
        self.state_label.setText(_STATES.get(state, state))
        tone = "error" if state in {"ERROR", "CLEANUP_FAILED"} or failed else "info"
        if state == "FINISHED" and not failed:
            tone = "warning" if summary.get("cancelled", 0) or summary.get("not_started", 0) else "success"
        self.state_label.setStyleSheet(f"color:{THEME[tone]};font-weight:700;")
        self._last_progress_tone = tone
        self._refresh_batch_progress(summary, tone)
        self._refresh_batch_elapsed()
        actionable_planned = summary.get("actionable_planned", 0)
        planned_skip = summary.get("planned_skip", 0)
        if self.controller.run_model.run_id is None and planned > 0:
            self.summary_label.set_segments([
                (f"作品 {total}（已選 {selected}）", "text", False),
                ("│", "separator", False),
                (f"待處理 {actionable_planned} 軌", "info", False),
                (f"將略過 {planned_skip} 軌", "muted", False),
                (f"總計 {planned} 軌", "text", False),
            ])
        else:
            active_works = summary.get("active_works", 0)
            success_n = summary.get("success", 0)
            skipped_n = summary.get("skipped", 0)
            copied_n = summary.get("copied", 0)
            transcribed_n = summary.get("transcribed", 0)
            self.summary_label.set_segments([
                (f"作品 {total}（已選 {selected}）", "text", False),
                (f"執行中 {active_works}", "info" if active_works else "muted", False),
                ("│", "separator", False),
                (f"成功 {success_n}", "success" if success_n else "muted", False),
                (f"失敗 {failed}", "error" if failed else "muted", bool(failed)),
                (f"略過 {skipped_n}", "muted", False),
                (f"複製 {copied_n}", "muted", False),
                (f"僅轉錄 {transcribed_n}", "muted", False),
            ])
        self.selection_label.setText(f"已選 {selected} / {total}")
        safe = self.controller.safe_to_edit
        self.asr_chip.set_clickable(safe)
        self.translation_chip.set_clickable(safe)
        self._sync_busy_timer()
        selectable = summary.get("selectable_works", total)
        pending_ids = self.controller.run_model._pending_work_ids
        failed_ids = self.controller.run_model._failed_work_ids
        self.select_all_button.setEnabled(safe and selectable > 0 and selected < selectable)
        self.select_pending_button.setEnabled(safe and bool(pending_ids) and self.controller.run_model.selected_work_ids != pending_ids)
        self.select_failed_button.setVisible(bool(failed_ids))
        self.select_failed_button.setEnabled(safe and bool(failed_ids) and self.controller.run_model.selected_work_ids != failed_ids)
        self.deselect_all_button.setEnabled(safe and selected > 0)
        self._refresh_expansion_controls()
        for widget in (self.scan_button, self.clear_button, self.settings_button,
                       self.backend_button, self.browse_button, self.root_edit):
            widget.setEnabled(safe)
        self.start_button.setEnabled(safe and selected > 0 and planned > 0)
        self.stop_button.setEnabled(bool(self.controller.busy) or state == "CLEANUP_FAILED")
        self.journal_button.setEnabled(getattr(self.controller, "diagnostic_log_path", None) is not None
                                       or self.controller.last_run_dir is not None)
        self.output_button.setEnabled(bool(self.controller.root))
        self.output_button.setToolTip(f"開啟輸出所在根目錄：{self.controller.root}" if self.controller.root else "開啟輸出目錄")
        has_active = bool(self.controller.run_model.active_track_ids or self.controller.run_model.active_work_ids)
        self.jump_active_button.setVisible(has_active)
        self.tree.viewport().update()

    def _sync_taskbar_progress(self, ratio: float) -> None:
        hwnd = int(self.winId()) if self.isVisible() else 0
        state = self.controller.state
        summary = self.controller.run_model.summary()
        failed = summary.get("failed", 0)
        if state in {"SCANNING", "PREFLIGHT", "STARTING", "RECONCILING"}:
            self._taskbar.update(hwnd, "indeterminate", 0, 100)
        elif state == "RUNNING":
            tb_state = "error" if failed else "normal"
            self._taskbar.update(hwnd, tb_state, int(round(max(0.0, min(1.0, ratio)) * 1000)), 1000)
        elif state == "STOPPING":
            self._taskbar.update(hwnd, "paused", int(round(max(0.0, min(1.0, ratio)) * 1000)), 1000)
        elif state in {"ERROR", "CLEANUP_FAILED"}:
            self._taskbar.update(hwnd, "error", max(1, int(round(max(0.0, min(1.0, ratio)) * 1000))), 1000)
        else:
            self._taskbar.clear(hwnd)

    def _focus_search(self):
        self.search_edit.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.search_edit.selectAll()

    def _clear_search_shortcut(self):
        if self.search_edit.text():
            self.search_edit.clear()

    def _scan_shortcut(self):
        if self.controller.safe_to_edit:
            self._scan()

    def _jump_to_active(self):
        model = self.controller.run_model
        target_id = next(iter(model.active_track_ids), None) or next(iter(model.active_work_ids), None)
        if target_id is None:
            return
        src_index = self.tree_model.index_for_id(target_id, 0)
        if not src_index.isValid():
            return
        proxy_index = self.proxy.mapFromSource(src_index)
        if not proxy_index.isValid():
            self.search_edit.clear()
            self.filter_combo.setCurrentIndex(0)
            proxy_index = self.proxy.mapFromSource(src_index)
        if not proxy_index.isValid():
            return
        parent = proxy_index.parent()
        if parent.isValid():
            self.tree.setExpanded(parent, True)
        self.tree.setCurrentIndex(proxy_index)
        self.tree.scrollTo(proxy_index, QAbstractItemView.ScrollHint.PositionAtCenter)

    def _refresh_batch_progress(self, summary=None, tone=None):
        summary = summary if summary is not None else self.controller.run_model.summary()
        tone = tone or getattr(self, "_last_progress_tone", "info")
        planned = summary.get("planned", 0)
        resolved = summary.get("resolved", 0)
        actionable_planned = summary.get("actionable_planned", 0)
        actionable_resolved = summary.get("actionable_resolved", 0)
        planned_skip = summary.get("planned_skip", 0)
        if actionable_planned > 0:
            self.batch_progress.set_progress(
                actionable_resolved,
                actionable_planned,
                tone,
                skipped=planned_skip,
                eta=self.controller.run_model.batch_eta(),
                active_fraction=summary.get("active_actionable_fraction", 0.0),
            )
        else:
            self.batch_progress.set_progress(
                resolved,
                planned,
                tone,
                all_skipped=planned > 0,
            )
        self._sync_taskbar_progress(self.batch_progress.ratio())

    def _refresh_batch_elapsed(self):
        elapsed = self.controller.run_model.batch_elapsed()
        self.batch_elapsed_label.setText("耗時 " + format_elapsed(elapsed))
        if self.controller.run_model.active_track_ids:
            self._refresh_batch_progress()

    def _backend(self, result):
        result = result or {}
        settings = default_settings()
        settings.update(self.controller.settings)
        asr = result.get("asr", {})
        translation = result.get("translation", {})
        backend = asr.get("backend", settings["transcribe_backend"])
        device = asr.get("device", settings["kotoba_device"] if backend == "kotoba" else "cuda")
        asr_state = self._backend_state(asr, result)
        device_display = str(device).upper()
        asr_suffix = f" · {device_display}" if asr.get("available") and not asr.get("checking") else ""
        self.asr_label.setText(f"ASR · {str(backend).upper()} | {asr_state}{asr_suffix}")
        from scripts.asmr_transcribe_lib.cli import _effective_transcribe_model
        model = _effective_transcribe_model(backend, settings.get("transcribe_model"))
        driver_note = "CUDA 驅動：執行前另行驗證。\n" if asr.get("driver_checked") is False and device == "cuda" else ""
        self.asr_label.setToolTip(
            f"ASR 後端：{backend}\n模型：{self._safe_backend_detail(model)}\n裝置：{device_display}\n"
            f"本機前置資源：{asr_state}\n{self._backend_error(asr, result)}{driver_note}"
            "推論：尚未驗證（不載入模型或執行測試轉錄）。")
        translation_state = "本次不需要" if self.controller.mode == "transcribe_only" else self._backend_state(translation, result, translation=True)
        self.translation_label.setText(f"Sakura LLM | {translation_state}")
        try:
            endpoint = urlsplit(settings["translate_api"])
            host = endpoint.hostname or ""
            host = f"[{host}]" if ":" in host else host
            if endpoint.port is not None:
                host += f":{endpoint.port}"
            # Display only the origin. Paths, queries and userinfo may contain credentials.
            endpoint_display = urlunsplit((endpoint.scheme, host, "", "", ""))
        except (TypeError, ValueError):
            endpoint_display = "無效 endpoint"
        self.translation_label.setToolTip(
            f"Sakura API：{endpoint_display}\n模型：{self._safe_backend_detail(settings['translate_model'])}\n"
            f"API 連線：{self._availability_detail(translation.get('api_reachable'))}\n"
            f"設定模型：{self._availability_detail(translation.get('model_available'))}\n"
            f"狀態：{translation_state}\n{self._backend_error(translation, result)}"
            "推論：尚未驗證（不送出生成請求）。")
        self.asr_label.setStyleSheet(f"color:{THEME['error'] if asr.get('error_code') else THEME['text'] if asr.get('available') else THEME['muted']};")
        self.translation_label.setStyleSheet(
            f"color:{THEME['error'] if translation.get('error_code') and self.controller.mode != 'transcribe_only' else THEME['text'] if translation.get('available') and self.controller.mode != 'transcribe_only' else THEME['muted']};"
        )
        self.asr_chip.set_tone(self._health_tone(asr, result))
        self.translation_chip.set_tone(
            "muted" if self.controller.mode == "transcribe_only"
            else self._health_tone(translation, result, translation=True)
        )

    def _recheck_backends(self):
        if self.controller.safe_to_edit:
            self.controller.check_backends()

    @staticmethod
    def _health_tone(stage, result, *, translation=False) -> str:
        if stage.get("checking"):
            return "warning"
        if stage.get("error_code") or result.get("error_code"):
            return "error"
        if translation:
            if stage.get("api_reachable") is False or stage.get("model_available") is False:
                return "error"
            if stage.get("api_reachable") is True and stage.get("model_available") is True:
                return "success"
        if "required" in stage and not stage["required"]:
            return "muted"
        if stage.get("available"):
            return "success"
        return "warning"

    def _backend_state(self, stage, result, *, translation=False):
        if stage.get("checking"):
            return "檢查中"
        if translation:
            if stage.get("api_reachable") is True:
                if stage.get("model_available") is False:
                    return "API 在線 · 模型不可用"
                if stage.get("model_available") is True:
                    return "API 在線 · 模型可用"
                return "API 在線 · 模型未確認"
            if stage.get("api_reachable") is False:
                return "無法連線"
        if stage.get("error_code"):
            return "檢查失敗" if translation else "本機不可用"
        if result.get("error_code"):
            return "檢查失敗"
        if "required" in stage and not stage["required"]:
            return "本計畫不需要"
        if stage.get("available"):
            return "API／模型可用" if translation else "本機可用"
        return "尚未驗證"

    @staticmethod
    def _availability_detail(value):
        return "可用" if value is True else "不可用" if value is False else "尚未確認"

    @staticmethod
    def _safe_backend_detail(value):
        text = str(value)
        if "://" in text:
            return "[已隱藏 URL；請於批次設定查看]"
        text = re.sub(r"(?i)(token|password|passwd|secret|api[_-]?key)\s*[:=]\s*\S+", r"\1=[已隱藏]", text)
        text = re.sub(r"(?i)\b(?:sk-|hf_)[A-Za-z0-9_-]+", "[已隱藏]", text)
        return text.replace("\n", " ").replace("\r", " ")[:240]

    @staticmethod
    def _backend_error(stage, result):
        code = str(stage.get("error_code") or result.get("error_code") or "")
        if not code:
            return ""
        # Error codes are safe diagnostics. Never echo raw backend exceptions or bodies.
        code = code if re.fullmatch(r"[A-Z][A-Z0-9_]{0,79}", code) else "BACKEND_CHECK_FAILED"
        reasons = {
            "SAKURA_UNREACHABLE": "無法連線至設定的 Sakura API，請檢查服務與連線設定。",
            "SAKURA_MODEL_MISSING": "API 可連線，但設定的模型 ID 不在服務提供的模型清單中。",
            "ASR_EXECUTABLE_MISSING": "找不到本機 XXL 執行檔，請檢查 ASR 設定。",
            "ASR_LOCAL_MODEL_MISSING": "找不到設定的本機 ASR 模型或必要模型檔案。",
            "ASR_LOCAL_MODEL_REQUIRED": "請設定完整的本機 ASR 模型目錄；不會自動下載模型。",
            "ASR_DEPENDENCY_MISSING": "缺少設定後端需要的本機 Python 套件。",
            "ASR_BACKEND_UNSUPPORTED": "不支援設定的 ASR 後端。",
            "ASR_DEVICE_UNSUPPORTED": "不支援設定的 ASR 運算裝置。",
            "ASR_CUDA_UNAVAILABLE": "本機 CUDA 裝置不可用，請檢查驅動程式與 ASR 裝置設定。",
            "ASR_COMPUTE_TYPE_UNSUPPORTED": "不支援設定的 ASR 計算精度。",
            "ASR_DEVICE_COMPUTE_MISMATCH": "設定的 ASR 裝置與計算精度不相容。",
            "ASR_CHECK_FAILED": "無法完成本機 ASR 前置資源檢查。",
            "TRANSLATION_ENDPOINT_INVALID": "Sakura API 位址格式無效，請檢查批次設定。",
            "TRANSLATION_CONNECTION_FAILED": "無法連線至 Sakura API，請檢查服務與連線設定。",
            "TRANSLATION_TIMEOUT": "Sakura API 未在時限內回應；可於服務恢復後重新檢查。",
            "TRANSLATION_HTTP_ERROR": "Sakura API 回傳 HTTP 錯誤，請檢查服務與存取設定。",
            "TRANSLATION_RESPONSE_INVALID": "Sakura API 未回傳有效的模型清單。",
            "TRANSLATION_RESPONSE_TOO_LARGE": "Sakura API 模型清單超過允許的檢查大小。",
            "TRANSLATION_MODEL_UNAVAILABLE": "API 可連線，但設定的模型 ID 不在服務提供的模型清單中。",
            "TRANSLATION_CHECK_FAILED": "無法完成 Sakura API 與模型可用性檢查。",
        }
        reason = reasons.get(code, "請檢查後端服務、本機模型與批次設定；詳細診斷請參閱完整日誌。")
        return f"錯誤：{code}\n{reason}\n"

    def _append_log(self, message):
        text = str(message)
        level = _classify_log_level(text)
        self._log_entries.append((level, text))
        self._refresh_log_counters()
        if self.log_issues_only.isChecked() and level not in {"error", "warn"}:
            return
        scrollbar = self.log_view.verticalScrollBar()
        previous = scrollbar.value()
        self.log_view.appendPlainText(text)
        if self.follow_log.isChecked():
            scrollbar.setValue(scrollbar.maximum())
        else:
            scrollbar.setValue(previous)

    def _refresh_log_counters(self):
        errors = sum(1 for level, _ in self._log_entries if level == "error")
        warns = sum(1 for level, _ in self._log_entries if level == "warn")
        self.log_error_badge.setText(f"{errors} 錯誤")
        self.log_error_badge.setVisible(errors > 0)
        self.log_warn_badge.setText(f"{warns} 警告")
        self.log_warn_badge.setVisible(warns > 0)

    def _refresh_log_view(self):
        issues_only = self.log_issues_only.isChecked()
        lines = [text for level, text in self._log_entries if not issues_only or level in {"error", "warn"}]
        self.log_view.setPlainText("\n".join(lines))
        if self.follow_log.isChecked():
            scrollbar = self.log_view.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())

    def _clear_log_display(self):
        self._log_entries.clear()
        self.log_view.clear()
        self._refresh_log_counters()

    def _toggle_logs(self, _checked=False, *, startup=False):
        visible = self.log_toggle.isChecked()
        if not startup and not visible and not self.log_view.isHidden():
            sizes = self.splitter.sizes()
            if sum(sizes):
                self._expanded_log_sizes = sizes
        self.log_view.setVisible(visible)
        self.log_toggle.setIcon(action_icon("chevron_down" if visible else "chevron_right"))
        self.log_panel.setMaximumHeight(16777215 if visible else 37)
        self.log_panel.setMinimumHeight(102 if visible else 37)
        if visible and getattr(self, "_expanded_log_sizes", None):
            self.splitter.setSizes(self._expanded_log_sizes)
        self.preferences.setValue("logs/visible", visible)

    def _open_output(self):
        root = self.controller.root
        if root:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(root)))

    def _open_journal(self):
        diagnostic = getattr(self.controller, "diagnostic_log_path", None)
        if diagnostic is not None and Path(diagnostic).is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(diagnostic)))
            return
        directory = self.controller.last_run_dir
        if directory is None:
            self._append_log("目前尚無執行日誌。")
            return
        path = Path(directory) / "events.jsonl"
        if path.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
        else:
            self._append_log("本次執行日誌尚未建立。")

    def _select_all_works(self, selected: bool):
        if self.controller.safe_to_edit:
            self.controller.run_model.set_all_works_selected(selected)

    def _select_pending_works(self):
        if self.controller.safe_to_edit:
            self.controller.run_model.set_selected_work_ids(self.controller.run_model.pending_work_ids())

    def _select_failed_works(self):
        if self.controller.safe_to_edit:
            self.controller.run_model.set_selected_work_ids(self.controller.run_model.failed_work_ids())

    def _set_all_expanded(self, expanded: bool):
        previous = self._restoring_expansion
        self._restoring_expansion = True
        try:
            temporary = self.filter_combo.currentData() in ISSUE_FILTERS
            if not expanded and not temporary:
                self._expanded_work_ids.clear()
            for row in range(self.proxy.rowCount()):
                index = self.proxy.index(row, 0)
                node = index.data(ROLE_NODE)
                self.tree.setExpanded(index, expanded)
                if expanded and not temporary and node and node["kind"] == "work":
                    self._expanded_work_ids.add(node["id"])
        finally:
            self._restoring_expansion = previous

    def _open_local_path(self, path: Path):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _copy_text(self, text: str):
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(str(text))

    def _track_error_path(self, track_id: str) -> Path | None:
        run_dir = self.controller.last_run_dir
        run_id = self.controller.run_model.run_id
        if run_dir is None or not run_id or Path(run_dir).name != run_id:
            return None
        try:
            candidate = safe_ref(run_dir, f"logs/{track_id}.error.json")
        except (OSError, ValueError):
            return None
        return candidate if candidate.is_file() else None

    def _format_track_failure_summary(self, track, state) -> str:
        lines = [f"音檔：{track.task.audio_path.name}"]
        error_path = self._track_error_path(track.track_id)
        detail = None
        if error_path is not None:
            try:
                loaded = read_json(error_path)
                if loaded.get("track_id") == track.track_id:
                    detail = loaded
            except (OSError, ValueError):
                detail = None
        if isinstance(detail, dict):
            if detail.get("code"):
                lines.append(f"錯誤代碼：{detail['code']}")
            if detail.get("stage"):
                lines.append(f"失敗階段：{detail['stage']}")
            if detail.get("reason"):
                lines.append(f"說明：{detail['reason']}")
        elif state.status == "failed":
            lines.append(f"錯誤代碼：{state.reason or 'TRACK_EXECUTION_FAILED'}")
            if state.stage:
                lines.append(f"失敗階段：{state.stage}")
        elif state.status in {"not_started", "cancelled", "interrupted"}:
            lines.append("說明：" + ("依賴音軌未完成" if state.reason == "dependency_failed" else "批次中斷或停止"))
        completion = self.controller.run_model.completion
        if completion:
            lines.extend(note for note in completion.notes.get(track.track_id, ()) if note not in state.warnings)
        if state.warnings:
            lines.append("警告：" + ", ".join(state.warnings))
        return "\n".join(lines)

    def _show_track_failure_summary(self, track, state):
        summary = self._format_track_failure_summary(track, state)
        title = "失敗摘要" if state.status == "failed" else "問題摘要"
        self._append_log(f"[{title}] " + summary.replace("\n", " | "))
        QMessageBox.information(self, "音軌" + title, summary)

    def _track_subtitle_path(self, track) -> Path | None:
        plan = self.controller.run_model.plan
        if plan is None:
            return None
        task = track.task
        if plan.mode == "transcribe_only":
            candidates = (task.transcribe_srt_path, task.final_srt_path, task.existing_subtitle_path)
        else:
            candidates = (task.final_srt_path, task.existing_subtitle_path, task.transcribe_srt_path)
        for candidate in candidates:
            if candidate is None:
                continue
            path = Path(candidate)
            if path.is_file() and is_within_resolved(path, plan.root):
                return path
        return None

    def _preview_subtitle(self, srt_path: Path):
        dialog = SrtPreviewDialog(srt_path, self, open_external=self._open_local_path)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.open()
        return dialog

    def _on_tree_double_clicked(self, index):
        if not index.isValid():
            return
        node = index.data(ROLE_NODE)
        if not isinstance(node, dict) or node.get("kind") != "track":
            return
        track = self.controller.run_model.track_index.get(node["id"])
        state = self.controller.run_model.tracks.get(node["id"])
        if track is None or state is None:
            return
        completion = self.controller.run_model.completion
        has_problem = (
            state.status in {"failed", "cancelled", "interrupted", "not_started"}
            or bool(state.warnings)
            or bool(completion and track.track_id in completion.notes)
        )
        srt_path = self._track_subtitle_path(track)
        if state.status == "failed" or (has_problem and srt_path is None):
            self._show_track_failure_summary(track, state)
        elif srt_path is not None:
            self._preview_subtitle(srt_path)
        elif has_problem:
            self._show_track_failure_summary(track, state)

    def _build_tree_context_menu(self, index) -> QMenu | None:
        if not index.isValid():
            return None
        plan = self.controller.run_model.plan
        node = index.data(ROLE_NODE)
        if plan is None or not isinstance(node, dict):
            return None
        menu = QMenu(self.tree)
        if node["kind"] == "work":
            work = self.controller.run_model.work_index.get(node["id"])
            if work is None:
                return None
            folder = plan.root if work.kind == "synthetic_root" else (plan.root / work.relative_path)
            valid_folder = folder.is_dir() and is_within_resolved(folder, plan.root)
            open_act = menu.addAction("開啟作品資料夾")
            open_act.setEnabled(valid_folder)
            if valid_folder:
                open_act.triggered.connect(lambda _checked=False, p=folder: self._open_local_path(p))
            name = plan.root.name if work.kind == "synthetic_root" else work.relative_path
            menu.addAction("複製作品名稱").triggered.connect(lambda _checked=False, s=name: self._copy_text(s))
            menu.addAction("複製資料夾路徑").triggered.connect(lambda _checked=False, s=str(folder): self._copy_text(s))
            return menu
        if node["kind"] == "track":
            track = self.controller.run_model.track_index.get(node["id"])
            state = self.controller.run_model.tracks.get(node["id"])
            if track is None:
                return None
            srt_path = self._track_subtitle_path(track)
            if srt_path is not None:
                menu.addAction("快速預覽字幕（.srt）").triggered.connect(
                    lambda _checked=False, p=srt_path: self._preview_subtitle(p)
                )
                menu.addAction("開啟字幕檔（.srt）").triggered.connect(
                    lambda _checked=False, p=srt_path: self._open_local_path(p)
                )
                menu.addSeparator()
            folder = track.task.audio_path.parent
            valid_folder = folder.is_dir() and is_within_resolved(folder, plan.root)
            open_act = menu.addAction("開啟所在資料夾")
            open_act.setEnabled(valid_folder)
            if valid_folder:
                open_act.triggered.connect(lambda _checked=False, p=folder: self._open_local_path(p))
            menu.addAction("複製音檔名稱").triggered.connect(
                lambda _checked=False, s=track.task.audio_path.name: self._copy_text(s)
            )
            menu.addAction("複製音檔路徑").triggered.connect(
                lambda _checked=False, s=str(track.task.audio_path): self._copy_text(s)
            )
            completion = self.controller.run_model.completion
            if state is not None and (state.status in {"failed", "cancelled", "interrupted", "not_started"}
                                      or state.warnings or completion and track.track_id in completion.notes):
                menu.addSeparator()
                menu.addAction("檢視失敗摘要" if state.status == "failed" else "檢視問題摘要").triggered.connect(
                    lambda _checked=False, t=track, st=state: self._show_track_failure_summary(t, st)
                )
                error_path = self._track_error_path(track.track_id)
                if error_path is not None:
                    menu.addAction("開啟錯誤診斷檔").triggered.connect(
                        lambda _checked=False, p=error_path: self._open_local_path(p)
                    )
            return menu
        return None

    def _show_tree_context_menu(self, pos):
        index = self.tree.indexAt(pos)
        menu = self._build_tree_context_menu(index)
        if menu is not None:
            menu.exec(self.tree.viewport().mapToGlobal(pos))

    def _safe_close(self):
        # close_ready means native cleanup was verified. Finalize the controller's
        # timer/executor lifecycle before allowing the actual window close.
        if not self.controller.request_close():
            return
        self._close_authorized = True
        self.close()

    def closeEvent(self, event):
        if self._close_authorized or self.controller.request_close():
            self._busy_timer.stop()
            self._taskbar.clear(int(self.winId()) if self.isVisible() else 0)
            self._taskbar.close()
            self._save_window_state()
            QApplication.instance().removeEventFilter(self)
            event.accept()
        else:
            event.ignore()
