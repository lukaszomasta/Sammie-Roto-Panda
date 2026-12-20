# sammie/model_paths.py
"""
Where model files live: checkpoints/ next to Sammie, plus any folders listed in
model_paths.yaml (same idea as ComfyUI's extra_model_paths.yaml, no symlinks needed).

Every model path in Sammie is written relative to the checkpoints/ layout, e.g.
"sam2.1_hiera_large.pt" or "ltx_alpha/ltx-2.5-video-vae-bf16.safetensors". Each folder in
model_paths.yaml has that same layout. A file is looked up in the listed folders in order,
then in checkpoints/. Downloads go to the first folder marked `is_default: true` that exists on
this machine (checkpoints/ if none does). A folder entry may also send one model folder somewhere else:

    studio_share:
        base_path: /aistore/models/sammie-roto2
        is_default: true
        ltx_alpha: /fast_nvme/ltx_alpha      # absolute, or relative to base_path

Relative base_path values are relative to the Sammie folder. Set SAMMIE_MODEL_PATHS to use a
config file somewhere else. The file is read once; reload() re-reads it.
"""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_DIR = os.path.join(ROOT, "checkpoints")
CONFIG_NAME = "model_paths.yaml"

_bases = None  # list of dicts: name, path, overrides, default
_error = None


def config_path():
    return os.environ.get("SAMMIE_MODEL_PATHS") or os.path.join(ROOT, CONFIG_NAME)


def _load():
    """Parse model_paths.yaml into search bases; checkpoints/ is always searched last."""
    global _bases, _error
    _error = None
    bases = []
    path = config_path()
    if os.path.isfile(path):
        try:
            import yaml

            with open(path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            if not isinstance(data, dict):
                raise ValueError("expected named entries at the top level")
            for name, entry in data.items():
                if not isinstance(entry, dict) or not entry.get("base_path"):
                    raise ValueError(f"entry '{name}' has no base_path")
                base = os.path.expanduser(os.path.expandvars(str(entry["base_path"])))
                base = os.path.normpath(os.path.join(ROOT, base))
                overrides = {}
                for key, value in entry.items():
                    if key in ("base_path", "is_default") or value is None:
                        continue
                    value = os.path.expanduser(os.path.expandvars(str(value)))
                    overrides[str(key)] = os.path.normpath(os.path.join(base, value))
                bases.append({"name": str(name), "path": base, "overrides": overrides,
                              "default": bool(entry.get("is_default"))})
        except Exception as e:  # a broken file must not stop Sammie; checkpoints/ still works
            _error = f"{path}: {e}"
            print(f"Warning: ignoring {CONFIG_NAME}: {e}")
            bases = []
    if not any(os.path.normcase(b["path"]) == os.path.normcase(LOCAL_DIR) for b in bases):
        bases.append({"name": "checkpoints", "path": LOCAL_DIR, "overrides": {}, "default": False})
    _bases = bases


def reload():
    _load()


def bases():
    """The search folders in order, as dicts (name, path, overrides, default)."""
    if _bases is None:
        _load()
    return list(_bases)


def config_error():
    """The reason model_paths.yaml was ignored, or None."""
    if _bases is None:
        _load()
    return _error


def _candidate(base, rel):
    rel = rel.replace("\\", "/").strip("/")
    head, _, rest = rel.partition("/")
    if head in base["overrides"]:
        path = os.path.join(base["overrides"][head], rest) if rest else base["overrides"][head]
    else:
        path = os.path.join(base["path"], rel)
    return os.path.normpath(path)  # one kind of separator (Windows messages)


def _strip(rel):
    """Accept "checkpoints/x" as well as "x"."""
    rel = str(rel).replace("\\", "/")
    for prefix in ("./checkpoints/", "checkpoints/"):
        if rel.startswith(prefix):
            return rel[len(prefix):]
    return "" if rel in ("checkpoints", "./checkpoints") else rel


def download_base():
    """The first is_default folder that exists on this machine, else checkpoints/.

    So one model_paths.yaml can name the same store twice, e.g. /adv/main/... for Linux and
    \\\\adv\\main\\... for Windows, both is_default: each machine uses the one it can reach.
    """
    for b in bases():
        if b["default"] and os.path.isdir(b["path"]):
            return b
    return next(b for b in bases() if os.path.normcase(b["path"]) == os.path.normcase(LOCAL_DIR))


def target(rel):
    """Where a missing file or folder `rel` should be written (the default folder)."""
    return _candidate(download_base(), _strip(rel))


def find(rel):
    """The first existing copy of `rel` (a file or folder); otherwise its download target."""
    rel = _strip(rel)
    for b in bases():
        p = _candidate(b, rel)
        if os.path.exists(p):
            return p
    return target(rel)


def find_dir(rel, required=()):
    """A model folder: the first one holding every file in `required` (or simply existing,
    when nothing is required); otherwise the download target. Use this for loaders that take
    a folder (from_pretrained and the like), so all of that model's files come from one place."""
    rel = _strip(rel)
    for b in bases():
        p = _candidate(b, rel)
        if os.path.isdir(p) and all(os.path.exists(os.path.join(p, r)) for r in required):
            return p
    return target(rel)


def describe():
    """Human-readable search order, for the Settings dialog and error messages."""
    lines = []
    for i, b in enumerate(bases(), 1):
        flags = " (downloads)" if b is download_base() else ""
        missing = "" if os.path.isdir(b["path"]) else "  [not found]"
        lines.append(f"{i}. {b['name']}: {b['path']}{flags}{missing}")
        for key, path in b["overrides"].items():
            lines.append(f"     {key} -> {path}")
    return "\n".join(lines)
