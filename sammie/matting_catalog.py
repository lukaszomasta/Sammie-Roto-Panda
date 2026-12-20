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
_VITMATTE = ("ViTMatte: MIT (code), Apache-2.0 (weights), but the weights are trained on "
             "Distinctions-646, a research-only dataset: research / non-commercial use.")
_MEMATTE = ("MEMatte: MIT (code), but the weights are trained on Composition-1k and AIM-500, "
            "research-only datasets: research / non-commercial use.")
_BIREFNET = ("BiRefNet: MIT (code and weights), but the matting weights are trained on research-only "
             "datasets (AIM-500, Distinctions-646, AM-2k, P3M-10k and others): research / non-commercial use.")
_RVM = ("Robust Video Matting: GPL-3.0 (code and weights), but trained partly on Distinctions-646 and "
        "Adobe Image Matting, research-only datasets: research / non-commercial use.")
_MODNET = "MODNet: Apache-2.0."
_RMBG = ("BRIA RMBG-1.4 licence: non-commercial use only; commercial use needs a paid licence "
         "from BRIA.")
_MATANY = "S-Lab License 1.0: non-commercial use only."
_VIDEOMAMA = ("VideoMaMa: CC BY-NC 4.0 (non-commercial); its Stable Video Diffusion weights are under "
              "the Stability AI Community License.")

MODELS = (
    MattingModel("LTX Alpha", COMMERCIAL, _LTX, label="LTX Alpha (check licensing)",
                 note="Finest edges; slowest, needs ~32 GB VRAM (streams from RAM on smaller GPUs)."),
    MattingModel("CorridorKey", COMMERCIAL, _CK,
                 note="Built for green/blue screen; also predicts the clean foreground colour."),
    MattingModel("MODNet", COMMERCIAL, _MODNET,
                 note="Per-frame portrait (people) model, very fast; steered by the SAM mask."),
    MattingModel("MatAnyone", RESEARCH, _MATANY, note="Video matting with memory; fast."),
    MattingModel("MatAnyone2", RESEARCH, _MATANY, note="Video matting with memory; fast."),
    MattingModel("VideoMaMa", RESEARCH, _VIDEOMAMA, note="Higher quality but slower and uses more VRAM."),
    MattingModel("BiRefNet", RESEARCH, _BIREFNET,
                 note="Per-frame, any subject; steered by the SAM mask. 1024 px model."),
    MattingModel("BiRefNet HR", RESEARCH, _BIREFNET,
                 note="Per-frame, any subject; steered by the SAM mask. 2048 px model, finer detail."),
    MattingModel("RVM", RESEARCH, _RVM, label="RVM MobileNetV3",
                 note="Robust Video Matting: video model for people, fast; steered by the SAM mask."),
    MattingModel("RVM ResNet50", RESEARCH, _RVM,
                 note="Robust Video Matting: video model for people; steered by the SAM mask."),
    MattingModel("ViTMatte Small", RESEARCH, _VITMATTE, note="Per-frame, trimap from the SAM mask."),
    MattingModel("ViTMatte Base", RESEARCH, _VITMATTE, note="Per-frame, trimap from the SAM mask."),
    MattingModel("MEMatte Small", RESEARCH, _MEMATTE, note="Per-frame, trimap from the SAM mask."),
    MattingModel("MEMatte Base", RESEARCH, _MEMATTE, note="Per-frame, trimap from the SAM mask."),
    MattingModel("MEMatte Robust", RESEARCH, _MEMATTE, note="Per-frame, trimap from the SAM mask."),
    MattingModel("RMBG-1.4", RESEARCH, _RMBG,
                 note="BRIA background removal, per-frame, any subject; steered by the SAM mask."),
)

BY_ID = {m.id: m for m in MODELS}

# Models that ignore the "Internal Resolution" setting (they size frames themselves).
OWN_RESOLUTION = {"LTX Alpha", "BiRefNet", "BiRefNet HR", "RVM", "RVM ResNet50", "MODNet", "RMBG-1.4"}


def tooltip(model_id):
    m = BY_ID.get(model_id)
    if m is None:
        return ""
    return "\n".join(x for x in (m.note, m.licence) if x)


DEFAULT_ID = "MatAnyone2"  # the session default (settings_manager)


def fill_combo(combo):
    """Fill a QComboBox: a non-selectable header per group, then its models (id as item data).

    The default model is selected, so a header is never current before settings are applied.
    """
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
    select(combo, DEFAULT_ID)


def select(combo, model_id):
    """Select model_id in a combo filled by fill_combo (falls back to the first model)."""
    index = combo.findData(model_id)
    if index < 0:
        index = combo.findData(MODELS[0].id)
    combo.setCurrentIndex(index)
