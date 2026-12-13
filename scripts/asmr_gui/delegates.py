"""Owner-drawn status pills and progress bars without child widgets per catalog Track."""
from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QStyle, QStyledItemDelegate, QStyleOptionViewItem

from .tree_model import ROLE_NODE, TONE_COLORS

_BADGE_STYLE = {
    "active": ("#8ec1ff", "#6fa7ff", (111, 167, 255, 42), (111, 167, 255, 145), True),
    "success": ("#72e0b4", "#5cdbab", (92, 219, 171, 36), (92, 219, 171, 120), True),
    "danger": ("#ff9ba5", "#ff8795", (242, 126, 137, 48), (242, 126, 137, 160), True),
    "warning": ("#f4c878", "#f0bd70", (232, 187, 104, 42), (232, 187, 104, 145), True),
    "muted": ("#9aa9bc", "#8c98aa", (140, 152, 170, 28), (140, 152, 170, 90), False),
}


class StatusBadgeDelegate(QStyledItemDelegate):
    """Paints column-1 status labels as crisp semantic pills with optional status dots."""

    def paint(self, painter, option, index):
        node = index.data(ROLE_NODE)
        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        if not node or not text:
            return super().paint(painter, option, index)
        style_option = QStyleOptionViewItem(option)
        self.initStyleOption(style_option, index)
        style_option.text = ""
        style = option.widget.style() if option.widget else None
        if style:
            style.drawControl(QStyle.ControlElement.CE_ItemViewItem, style_option, painter, option.widget)
        tone = node.get("tone", "muted")
        fg_hex, dot_hex, bg_rgba, border_rgba, show_dot = _BADGE_STYLE.get(tone, _BADGE_STYLE["muted"])
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = QFont(option.font)
        font.setWeight(QFont.Weight.DemiBold)
        font.setPixelSize(12)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        max_pill_w = max(24.0, option.rect.width() - 12.0)
        dot_space = 13.0 if show_dot else 0.0
        horiz_pad = 18.0
        text_avail = max(12, int(max_pill_w - horiz_pad - dot_space))
        elided = metrics.elidedText(text, Qt.TextElideMode.ElideRight, text_avail)
        pill_w = min(max_pill_w, metrics.horizontalAdvance(elided) + horiz_pad + dot_space)
        pill_h = min(22.0, max(18.0, option.rect.height() - 8.0))
        top = option.rect.top() + (option.rect.height() - pill_h) / 2.0
        rect = QRectF(option.rect.left() + 6.0, top, pill_w, pill_h)
        radius = pill_h / 2.0
        painter.setPen(QPen(QColor(*border_rgba), 1.0))
        painter.setBrush(QColor(*bg_rgba))
        painter.drawRoundedRect(rect, radius, radius)
        text_left = rect.left() + 9.0
        if show_dot:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(dot_hex))
            painter.drawEllipse(QPointF(text_left + 3.5, rect.center().y()), 3.2, 3.2)
            text_left += dot_space
        painter.setPen(QColor(fg_hex))
        text_rect = QRectF(text_left, rect.top(), max(0.0, rect.right() - 8.0 - text_left), rect.height())
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided)
        painter.restore()


class ProgressDelegate(QStyledItemDelegate):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.stripe_offset = 0
        self._mono_font = QFont("Cascadia Mono")
        self._mono_font.setStyleHint(QFont.StyleHint.Monospace)
        self._mono_font.setPixelSize(12)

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
                    tint.setAlpha(72)
                    painter.setPen(QPen(tint, 6))
                    shift = int(self.stripe_offset) % 16
                    x = int(rect.left()) - int(rect.height()) - 16 + shift
                    while x < rect.right() + 16:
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
        if any(ch.isdigit() for ch in progress["caption"]):
            painter.setFont(self._mono_font)
        text_rect = option.rect.adjusted(14, 0, -16, 0)
        caption = painter.fontMetrics().elidedText(progress["caption"], Qt.TextElideMode.ElideRight, text_rect.width())
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, caption)
        painter.restore()
