"""Progress painting without a child widget for every catalog Track."""
from __future__ import annotations

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QStyle, QStyledItemDelegate, QStyleOptionViewItem

from .tree_model import ROLE_NODE, TONE_COLORS


class ProgressDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index):
        node = index.data(ROLE_NODE)
        if not node:
            return super().paint(painter, option, index)
        style_option = QStyleOptionViewItem(option)
        self.initStyleOption(style_option, index)
        style_option.text = ""
        style = option.widget.style() if option.widget else None
        if style:
            style.drawControl(QStyle.ControlElement.CE_ItemViewItem, style_option, painter, option.widget)
        progress = node["progress"]
        color = QColor(TONE_COLORS.get(node["tone"], TONE_COLORS["muted"]))
        rect = QRectF(option.rect.adjusted(8, 5, -12, -5))
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        mode, ratio = progress["mode"], progress.get("ratio")
        status = node.get("status")
        if mode in {"aggregate", "reported", "indeterminate"}:
            painter.setPen(QPen(QColor("#31465e"), 1))
            painter.setBrush(QColor("#1e2b3a"))
            painter.drawRoundedRect(rect, 5, 5)
            if ratio is not None:
                clamped = min(1.0, max(0.0, float(ratio)))
                if clamped > 0:
                    fill = QRectF(rect)
                    fill.setWidth(max(4.0, rect.width() * clamped))
                    tint = QColor(color)
                    tint.setAlpha(110)
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(tint)
                    painter.drawRoundedRect(fill, 5, 5)
                    # Crisp bottom accent line keeps progress immediately legible at low percentages.
                    accent = QRectF(fill.left() + 1, fill.bottom() - 2.0, max(2.0, fill.width() - 2), 2.0)
                    painter.setBrush(color)
                    painter.drawRoundedRect(accent, 1, 1)
            elif mode == "indeterminate":
                if progress.get("waiting"):
                    # Subtle dashed outline distinguishes queued/waiting tracks from active GPU work.
                    pen = QPen(QColor("#526b85"), 1, Qt.PenStyle.DashLine)
                    painter.setPen(pen)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 5, 5)
                else:
                    # A striped busy band conveys activity, never a guessed ratio.
                    painter.setClipRect(rect)
                    tint = QColor(color)
                    tint.setAlpha(65)
                    painter.setPen(QPen(tint, 6))
                    x = int(rect.left()) - int(rect.height())
                    while x < rect.right():
                        painter.drawLine(x, int(rect.bottom()), x + int(rect.height()), int(rect.top()))
                        x += 16
                    painter.setClipping(False)
        elif mode == "terminal" and status in {"success", "transcribed", "copied", "failed"}:
            tint = QColor(color)
            tint.setAlpha(48)
            border = QColor(color)
            border.setAlpha(110)
            painter.setPen(QPen(border, 1))
            painter.setBrush(tint)
            painter.drawRoundedRect(rect, 5, 5)
        text_color = QColor("#f0f5fa") if mode in {"aggregate", "reported"} and ratio is not None and ratio > 0 else color
        painter.setPen(text_color)
        text_rect = option.rect.adjusted(14, 0, -16, 0)
        caption = painter.fontMetrics().elidedText(progress["caption"], Qt.TextElideMode.ElideRight, text_rect.width())
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, caption)
        painter.restore()
