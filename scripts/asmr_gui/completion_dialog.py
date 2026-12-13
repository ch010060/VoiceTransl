"""Non-blocking batch result dialog."""
from string import Template

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from .run_model import format_elapsed
from .theme import THEME

_DIALOG_STYLE = Template("""
    QDialog { background:$window; }
    QLabel { color:#cad9e8; font-size:13px; background:transparent; }
    QFrame#metrics { background:$surface; border:1px solid $separator; border-radius:9px; }
    QLabel#caption { color:$muted; font-size:12px; }
    QLabel#value { color:$text; font-family:'Cascadia Mono','Consolas'; font-size:19px; font-weight:600; }
    QPushButton { background:$control; color:$text; border:1px solid $border;
                  border-radius:6px; padding:7px 16px; min-width:58px; }
    QPushButton#primary { background:$primary; border-color:#65b3ff; color:white; font-weight:600; }
    QPushButton:hover, QPushButton#primary:hover { background:#348ae1; }
""").substitute(THEME)


class CompletionDialog(QDialog):
    def __init__(self, summary, elapsed, parent=None):
        super().__init__(parent)
        self.setWindowTitle("批次執行結果")
        self.setMinimumWidth(490)
        self.setStyleSheet(_DIALOG_STYLE)
        color, background, symbol = {
            "success": (THEME["success"], "#193735", "✓"),
            "warning": (THEME["warning"], "#3a3228", "⚠"),
            "error": (THEME["error"], "#3b2731", "×"),
            "stopped": (THEME["muted"], "#29394b", "■"),
        }[summary.tone]
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(14)
        header = QHBoxLayout()
        header.setSpacing(14)
        icon = QLabel(symbol)
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon.setFixedSize(50, 50)
        icon.setStyleSheet(f"color:{color}; background:{background};border-radius:25px;font:26px 'Segoe UI Symbol';")
        header.addWidget(icon)
        text = QVBoxLayout()
        heading = QLabel(summary.title)
        heading.setStyleSheet(f"font-size:18px;font-weight:600;color:{color};")
        text.addWidget(heading)
        text.addWidget(QLabel(summary.detail))
        header.addLayout(text, 1)
        layout.addLayout(header)
        panel = QFrame()
        panel.setObjectName("metrics")
        metrics = QHBoxLayout(panel)
        metrics.setContentsMargins(12, 13, 12, 13)
        for caption, value in (("完成作品", summary.works), ("完成音軌", summary.tracks),
                               ("總耗時", format_elapsed(elapsed))):
            column = QVBoxLayout()
            for name, content in (("caption", caption), ("value", value)):
                label = QLabel(content)
                label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                label.setObjectName(name)
                column.addWidget(label)
            metrics.addLayout(column, 1)
        layout.addWidget(panel)
        for title, content in summary.rows:
            row = QHBoxLayout()
            row.addWidget(QLabel(title))
            label = QLabel(content)
            label.setWordWrap(True)
            label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            row.addWidget(label, 1)
            layout.addLayout(row)
        buttons = QHBoxLayout()
        buttons.addStretch()
        close = QPushButton("關閉")
        close.clicked.connect(self.reject)
        buttons.addWidget(close)
        self.filter_code = "unfinished" if summary.tone == "stopped" else "issues"
        if summary.targets[self.filter_code]:
            primary = QPushButton("查看未完成作品" if summary.tone == "stopped" else "查看問題作品")
            primary.clicked.connect(self.accept)
            buttons.addWidget(primary)
        else:
            primary = close
        primary.setObjectName("primary")
        primary.setDefault(True)
        layout.addLayout(buttons)
