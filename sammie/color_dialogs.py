# sammie/color_dialogs.py
"""Colour-management dialogs and widgets (OCIO through OpenImageIO)."""
from PySide6.QtWidgets import (QDialog, QFormLayout, QComboBox, QDialogButtonBox, QLabel,
                               QVBoxLayout, QWidget, QHBoxLayout)

from sammie import color


def fill_colorspaces(combo, select=""):
    combo.blockSignals(True)
    combo.clear()
    combo.addItems(color.colorspaces())
    i = combo.findText(select)
    combo.setCurrentIndex(max(i, 0))
    combo.blockSignals(False)


class DisplayViewPicker(QWidget):
    """Two combos, OCIO display and view; the view list follows the display."""

    def __init__(self, display="", view="", parent=None, compact=False):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.display_combo = QComboBox()
        self.view_combo = QComboBox()
        self.display_combo.setToolTip("OCIO display")
        self.view_combo.setToolTip("OCIO view")
        if compact:
            lay.addWidget(QLabel("Display:"))
        lay.addWidget(self.display_combo)
        if compact:
            lay.addWidget(QLabel("View:"))
        lay.addWidget(self.view_combo)
        self.display_combo.currentTextChanged.connect(self._fill_views)
        self.set(display, view)

    def set(self, display="", view=""):
        d0, v0 = color.default_display_view()
        self.display_combo.blockSignals(True)
        self.display_combo.clear()
        self.display_combo.addItems(color.displays())
        i = self.display_combo.findText(display or d0)
        self.display_combo.setCurrentIndex(max(i, 0))
        self.display_combo.blockSignals(False)
        self._fill_views(self.display_combo.currentText(), view or v0)

    def _fill_views(self, display, view=None):
        current = view or self.view_combo.currentText()
        self.view_combo.blockSignals(True)
        self.view_combo.clear()
        self.view_combo.addItems(color.views(display))
        i = self.view_combo.findText(current)
        if i < 0:
            i = self.view_combo.findText(color.config().getDefaultViewName(display))
        self.view_combo.setCurrentIndex(max(i, 0))
        self.view_combo.blockSignals(False)
        self.view_combo.currentTextChanged.emit(self.view_combo.currentText())

    def value(self):
        return self.display_combo.currentText(), self.view_combo.currentText()


class ImportColorDialog(QDialog):
    """Asked when EXR/DPX footage is opened: its colourspace and the working display/view."""

    def __init__(self, path, count, guess, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Colour management")
        lay = QVBoxLayout(self)
        info = QLabel(
            f"{count} frame{'s' if count != 1 else ''}. Sammie works on 8-bit frames made through "
            "the display/view below; the original files stay referenced and are used for EXR/DPX "
            "exports.\nOCIO config: " + color.config_name())
        info.setWordWrap(True)
        lay.addWidget(info)
        form = QFormLayout()
        self.cs_combo = QComboBox()
        fill_colorspaces(self.cs_combo, guess)
        self.cs_combo.setToolTip("Colourspace of the footage (guessed from the file)")
        form.addRow("Input colourspace:", self.cs_combo)
        self.dv = DisplayViewPicker()
        form.addRow("Working display / view:", self.dv)
        lay.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def values(self):
        display, view = self.dv.value()
        return self.cs_combo.currentText(), display, view
