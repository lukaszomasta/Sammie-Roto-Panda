# sammie/color.py
"""
Colour management through OpenImageIO's built-in OpenColorIO.

Sammie's models and viewer work on 8-bit display-referred frames ("working frames").
Footage in a scene-linear or log colourspace (EXR, DPX) is turned into working frames with
an OCIO display/view transform at import; the original files stay referenced, so exports can
write the original pixels, and mattes applied to them, back in a proper colourspace.

The OCIO config comes from the app setting `ocio_config`:
    "" (default)  the $OCIO environment variable if it is set, else the built-in
                  ACES studio config (ocio://studio-config-latest)
    ocio://...    any config built into OpenColorIO
    a file path   a studio config (.ocio)
"""
import os
import re
import threading
from functools import lru_cache

import numpy as np

try:
    import OpenImageIO as oiio
    from OpenImageIO import ImageBuf, ImageBufAlgo, ImageSpec
except ImportError:  # the app still runs; managed import/export is unavailable
    oiio = None

BUILTIN_STUDIO = "ocio://studio-config-latest"
BUILTIN_CG = "ocio://cg-config-latest"

# Extensions read through OpenImageIO (cv2 cannot read EXR/DPX in this build)
MANAGED_EXTENSIONS = (".exr", ".dpx")

_lock = threading.Lock()


def available():
    return oiio is not None


# .........................................................................................
# Config
# .........................................................................................

def config_name():
    """The config Sammie uses: app setting, then $OCIO, then the built-in studio config."""
    try:
        from sammie.settings_manager import get_settings_manager
        name = (get_settings_manager().get_app_setting("ocio_config", "") or "").strip()
    except Exception:
        name = ""
    if not name:
        name = os.environ.get("OCIO", "").strip() or BUILTIN_STUDIO
    return os.path.expanduser(os.path.expandvars(name))


@lru_cache(maxsize=4)
def _config(name):
    cfg = oiio.ColorConfig(name)
    if cfg.geterror() or cfg.getNumColorSpaces() == 0:
        raise ValueError(f"Could not load OCIO config '{name}': {cfg.geterror() or 'no colourspaces'}")
    return cfg


def config(name=None):
    return _config(name or config_name())


def config_error(name=None):
    """None if the config loads, else the error text."""
    if oiio is None:
        return "OpenImageIO is not installed"
    try:
        config(name)
        return None
    except Exception as e:
        return str(e)


def colorspaces(name=None):
    return list(config(name).getColorSpaceNames())


def displays(name=None):
    return list(config(name).getDisplayNames())


def views(display, name=None):
    return list(config(name).getViewNames(display))


def default_display_view(name=None):
    cfg = config(name)
    display = cfg.getDefaultDisplayName()
    return display, cfg.getDefaultViewName(display)


def role(role_name, name=None):
    try:
        return config(name).getColorSpaceNameByRole(role_name) or ""
    except Exception:
        return ""


def is_linear(colorspace, name=None):
    try:
        return bool(config(name).isColorSpaceLinear(colorspace, "scene")) or \
               bool(config(name).isColorSpaceLinear(colorspace, "display"))
    except Exception:
        return "linear" in colorspace.lower() or colorspace in ("ACEScg", "ACES2065-1")


def srgb_colorspace(name=None):
    """The config's sRGB texture space, used for 8-bit (video, PNG, JPG) sources."""
    cs = role("texture_paint", name) or role("color_picking", name)
    if cs:
        return cs
    for c in colorspaces(name):
        if "srgb" in c.lower() and "display" not in c.lower():
            return c
    return "sRGB"


# .........................................................................................
# Guessing the colourspace of a file
# .........................................................................................

def guess_colorspace(path, name=None):
    """Best guess for a file's colourspace: OCIO file rules, header hints, then file type."""
    cfg = config(name)
    names = set(cfg.getColorSpaceNames())
    try:
        from_rules = cfg.getColorSpaceFromFilepath(path)
        if from_rules and from_rules in names and not cfg.filepathOnlyMatchesDefaultRule(path):
            return from_rules
    except Exception:
        pass
    # A colourspace name in the file name, e.g. plate_ACEScg.1001.exr
    base = os.path.basename(path).lower()
    for cs in sorted(names, key=len, reverse=True):
        token = re.sub(r"[^a-z0-9]+", "", cs.lower())
        if len(token) >= 5 and token in re.sub(r"[^a-z0-9]+", "", base):
            return cs
    spec = read_spec(path)
    hint = (spec.get_string_attribute("oiio:ColorSpace") if spec is not None else "") or ""
    if hint in names:
        return hint
    ext = os.path.splitext(path)[1].lower()
    if ext == ".dpx":
        transfer = (spec.get_string_attribute("dpx:Transfer") if spec is not None else "").lower()
        if "log" in transfer:
            for cs in ("ADX10", "ACEScct"):
                if cs in names:
                    return cs
        return srgb_colorspace(name)
    if spec is not None and spec.format.basetype in (oiio.HALF, oiio.FLOAT):
        return role("scene_linear", name) or "ACEScg"
    return srgb_colorspace(name)


# .........................................................................................
# Reading / converting / writing
# .........................................................................................

def read_spec(path):
    inp = oiio.ImageInput.open(path)
    if inp is None:
        oiio.geterror()
        return None
    spec = inp.spec()
    inp.close()
    return spec


def read_float(path):
    """RGB float32 HxWx3 (an alpha channel, if any, is dropped; grey is expanded)."""
    buf = ImageBuf(path)
    if buf.has_error:
        raise IOError(f"Could not read {path}: {buf.geterror()}")
    px = buf.get_pixels(oiio.FLOAT)
    if px.ndim == 2:
        px = px[..., None]
    if px.shape[2] == 1:
        px = np.repeat(px, 3, axis=2)
    return np.ascontiguousarray(px[..., :3], dtype=np.float32)


def _buf(rgb):
    rgb = np.ascontiguousarray(rgb, dtype=np.float32)
    h, w, c = rgb.shape
    buf = ImageBuf(ImageSpec(w, h, c, oiio.FLOAT))
    buf.set_pixels(oiio.ROI(), rgb)
    return buf


def _check(buf, what):
    if buf.has_error:
        raise RuntimeError(f"OCIO {what} failed: {buf.geterror()}")
    return buf


def convert(rgb, src, dst, name=None):
    """Float RGB from colourspace src to dst."""
    if not src or not dst or src == dst:
        return rgb.astype(np.float32, copy=False)
    out = ImageBufAlgo.colorconvert(_buf(rgb), src, dst, unpremult=False,
                                    colorconfig=name or config_name())
    return _check(out, f"{src} -> {dst}").get_pixels(oiio.FLOAT)


def to_display(rgb, src, display, view, name=None):
    """Float RGB in colourspace src through a display/view, as display-referred float 0..1."""
    out = ImageBufAlgo.ociodisplay(_buf(rgb), display, view, fromspace=src, unpremult=False,
                                   colorconfig=name or config_name())
    return _check(out, f"display {display}/{view}").get_pixels(oiio.FLOAT)


def from_display(rgb, dst, display, view, name=None):
    """Inverse of to_display: display-referred float 0..1 back to colourspace dst."""
    out = ImageBufAlgo.ociodisplay(_buf(rgb), display, view, fromspace=dst, unpremult=False,
                                   inverse=True, colorconfig=name or config_name())
    return _check(out, f"inverse display {display}/{view}").get_pixels(oiio.FLOAT)


def to_uint8(rgb):
    return (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def frame_number(path):
    """Frame number at the end of a file name (test.1001.exr -> 1001), or None."""
    m = re.search(r"(\d+)$", os.path.splitext(os.path.basename(path))[0])
    return int(m.group(1)) if m else None


def fps_from_spec(spec, default=24.0):
    if spec is None:
        return default
    for key in ("FramesPerSecond", "captureRate", "dpx:FrameRate", "dpx:TemporalFrameRate"):
        a = spec.getattribute(key)
        if a is None:
            continue
        try:
            if isinstance(a, (tuple, list)) and len(a) == 2:
                v = float(a[0]) / float(a[1])
            else:
                v = float(a)
            if 1.0 <= v <= 240.0:
                return v
        except (TypeError, ValueError, ZeroDivisionError):
            continue
    return default


def write_exr(path, channels, half=True, compression="zip"):
    """Write an EXR from {channel_name: HxW float array}; names like 'R', 'matte.A', '1_hair'."""
    names = list(channels)
    h, w = channels[names[0]].shape[:2]
    spec = ImageSpec(w, h, len(names), oiio.HALF if half else oiio.FLOAT)
    spec.channelnames = tuple(names)
    alpha = [i for i, n in enumerate(names) if n == "A"]
    spec.alpha_channel = alpha[0] if alpha else -1
    spec.attribute("compression", compression)
    data = np.stack([np.asarray(channels[n], np.float32) for n in names], axis=-1)
    _write(path, spec, data)


def write_dpx(path, data, bits=10):
    """Write a DPX (HxW grey, HxWx3 RGB or HxWx4 RGBA, float 0..1) at 10 or 16 bits."""
    data = np.asarray(data, np.float32)
    if data.ndim == 2:
        data = data[..., None]
    h, w, c = data.shape
    spec = ImageSpec(w, h, c, oiio.UINT16)
    spec.channelnames = {1: ("Y",), 3: ("R", "G", "B"), 4: ("R", "G", "B", "A")}[c]
    spec.alpha_channel = 3 if c == 4 else -1
    spec.attribute("oiio:BitsPerSample", int(bits))
    _write(path, spec, np.clip(data, 0.0, 1.0))


def _write(path, spec, data):
    out = oiio.ImageOutput.create(path)
    if out is None:
        raise IOError(f"No writer for {path}: {oiio.geterror()}")
    if not out.open(path, spec):
        raise IOError(f"Could not open {path}: {out.geterror()}")
    ok = out.write_image(np.ascontiguousarray(data, np.float32))
    out.close()
    if not ok:
        raise IOError(f"Could not write {path}: {out.geterror()}")


# .........................................................................................
# The session's source (colour-managed footage)
# .........................................................................................

class Source:
    """What the session knows about colour-managed footage, from its session settings."""

    def __init__(self, files, colorspace, display, view):
        self.files = files
        self.colorspace = colorspace
        self.display = display
        self.view = view

    @staticmethod
    def current():
        """The session's managed source, or None for video / 8-bit image footage."""
        try:
            from sammie.settings_manager import get_settings_manager
            s = get_settings_manager()
            files = s.get_session_setting("source_files", []) or []
            cs = s.get_session_setting("source_colorspace", "") or ""
            if not files or not cs or oiio is None:
                return None
            return Source(files, cs,
                          s.get_session_setting("working_display", "") or default_display_view()[0],
                          s.get_session_setting("working_view", "") or default_display_view()[1])
        except Exception:
            return None

    def path(self, frame):
        return self.files[frame] if 0 <= frame < len(self.files) else None

    def frame_numbers(self):
        nums = [frame_number(f) for f in self.files]
        if None in nums or len(set(nums)) != len(nums):
            return list(range(len(self.files)))
        return nums

    def read(self, frame, dst=None):
        """The original pixels of a frame as float RGB, in dst (default: the source colourspace)."""
        rgb = read_float(self.files[frame])
        return convert(rgb, self.colorspace, dst) if dst else rgb

    def working(self, frame, display=None, view=None):
        """The frame as 8-bit display-referred RGB through display/view (default: the working one)."""
        rgb = read_float(self.files[frame])
        return to_uint8(to_display(rgb, self.colorspace, display or self.display, view or self.view))

    def working_to(self, rgb8, dst):
        """8-bit working-frame RGB (e.g. CorridorKey's foreground) back to scene colourspace dst."""
        lin = from_display(rgb8.astype(np.float32) / 255.0, self.colorspace, self.display, self.view)
        return convert(lin, self.colorspace, dst) if dst else lin


# .........................................................................................
# Viewer display/view (only what the viewer shows; working frames are not changed)
# .........................................................................................

_viewer = {"display": "", "view": ""}
_viewer_cache = {}
_tls = threading.local()


def set_viewer_transform(display, view):
    with _lock:
        _viewer["display"], _viewer["view"] = display or "", view or ""
        _viewer_cache.clear()


def viewer_transform():
    return _viewer["display"], _viewer["view"]


class display_pass:
    """Context: frames loaded inside are for the viewer, so they may use the viewer's transform."""

    def __init__(self, active=True):
        self.active = active

    def __enter__(self):
        self.prev = getattr(_tls, "display", False)
        _tls.display = self.active

    def __exit__(self, *exc):
        _tls.display = self.prev


def viewer_frame(frame):
    """The frame through the viewer's display/view, or None when the working frame is right."""
    if not getattr(_tls, "display", False):
        return None
    display, view = _viewer["display"], _viewer["view"]
    if not display or not view:
        return None
    src = Source.current()
    if src is None or (display == src.display and view == src.view) or src.path(frame) is None:
        return None
    key = (src.path(frame), src.colorspace, display, view, config_name())
    with _lock:
        hit = _viewer_cache.get(key)
    if hit is not None:
        return hit
    try:
        img = src.working(frame, display, view)
    except Exception as e:
        print(f"Viewer transform failed: {e}")
        return None
    with _lock:
        if len(_viewer_cache) >= 24:
            _viewer_cache.pop(next(iter(_viewer_cache)))
        _viewer_cache[key] = img
    return img
