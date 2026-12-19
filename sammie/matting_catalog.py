# sammie/matting_catalog.py
"""
The matting models offered in the UI, grouped by what their licences allow.

Each model has an id (saved in session settings and used by create_matting_manager), the
label shown in the dropdown, its group and a short licence note for the tooltip. This is a
summary, not legal advice: README.md "Licenses" links the full texts.
"""

from dataclasses import dataclass

COMMERCIAL = "Commercial use"
RESEARCH = "Research / non-commercial"
GROUPS = (COMMERCIAL, RESEARCH)


@dataclass(frozen=True)
class MattingModel:
    id: str
    group: str
    licence: str
    label: str = ""
    note: str = ""

    @property
    def text(self):
        return self.label or self.id


_LTX = ("LTX-2.x Community License: free for organisations under US $10M annual revenue; "
        "larger ones need a commercial licence from Lightricks. Check the licence before use.")
_CK = ("Corridor Key Licence: may be used on commercial work, but not sold or offered as a paid "
       "service; organisations over US $20M annual revenue need a paid seat per user.")
_VITMATTE = "ViTMatte: MIT (code), Apache-2.0 (weights)."
_MEMATTE = "MEMatte: MIT."
_MATANY = "S-Lab License 1.0: non-commercial use only."
_VIDEOMAMA = ("VideoMaMa: CC BY-NC 4.0 (non-commercial); its Stable Video Diffusion weights are under "
              "the Stability AI Community License.")

MODELS = (
    MattingModel("LTX Alpha", COMMERCIAL, _LTX, label="LTX Alpha (check licensing)",
                 note="Finest edges; slowest, needs ~32 GB VRAM (streams from RAM on smaller GPUs)."),
    MattingModel("CorridorKey", COMMERCIAL, _CK,
                 note="Built for green/blue screen; also predicts the clean foreground colour."),
    MattingModel("ViTMatte Small", COMMERCIAL, _VITMATTE, note="Per-frame, trimap from the SAM mask."),
    MattingModel("ViTMatte Base", COMMERCIAL, _VITMATTE, note="Per-frame, trimap from the SAM mask."),
    MattingModel("MEMatte Small", COMMERCIAL, _MEMATTE, note="Per-frame, trimap from the SAM mask."),
    MattingModel("MEMatte Base", COMMERCIAL, _MEMATTE, note="Per-frame, trimap from the SAM mask."),
    MattingModel("MEMatte Robust", COMMERCIAL, _MEMATTE, note="Per-frame, trimap from the SAM mask."),
    MattingModel("MatAnyone", RESEARCH, _MATANY, note="Video matting with memory; fast."),
    MattingModel("MatAnyone2", RESEARCH, _MATANY, note="Video matting with memory; fast."),
    MattingModel("VideoMaMa", RESEARCH, _VIDEOMAMA, note="Higher quality but slower and uses more VRAM."),
)

BY_ID = {m.id: m for m in MODELS}


def tooltip(model_id):
    m = BY_ID.get(model_id)
    if m is None:
        return ""
    return "\n".join(x for x in (m.note, m.licence) if x)


def fill_combo(combo):
    """Fill a QComboBox: a non-selectable header per group, then its models (id as item data)."""
    from PySide6.QtCore import Qt

    combo.clear()
    for group in GROUPS:
        combo.addItem(f"— {group} —")
        header = combo.model().item(combo.count() - 1)
        header.setFlags(header.flags() & ~(Qt.ItemIsSelectable | Qt.ItemIsEnabled))
        font = header.font()
        font.setBold(True)
        header.setFont(font)
        for m in MODELS:
            if m.group == group:
                combo.addItem(f"    {m.text}", m.id)
                combo.setItemData(combo.count() - 1, tooltip(m.id), Qt.ToolTipRole)


def select(combo, model_id):
    """Select model_id in a combo filled by fill_combo (falls back to the first model)."""
    index = combo.findData(model_id)
    if index < 0:
        index = combo.findData(MODELS[0].id)
    combo.setCurrentIndex(index)
