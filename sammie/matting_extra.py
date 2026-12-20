# sammie/matting_extra.py
"""
Matting backends for models with no mask input: BiRefNet, MODNet, RVM and RMBG-1.4.

They pick a subject on their own. Sammie crops each frame to the SAM-tracked subject
(see MaskSteeredMattingManager) and clamps the matte to the grown, feathered SAM mask, so
anything outside the selection is removed. Unlike LTX Alpha, they get the plain crop: on a
background premultiplied to black they only matte the outline of the grown mask.

- BiRefNet (MIT) and RMBG-1.4 (BRIA, non-commercial) are per-frame models for any subject.
- MODNet (Apache-2.0) is a per-frame portrait (people) model.
- RVM (GPL-3.0) is a recurrent video model for people; its state carries from frame to frame.

Weights are downloaded on first use (sammie/model_downloader.py). BiRefNet, MODNet and RVM
code is vendored in sammie/birefnet, sammie/modnet and sammie/rvm; RMBG-1.4's model code is
downloaded with its weights, because it is under BRIA's licence.
"""

import gc
import os

import cv2
import numpy as np
import torch
from PySide6.QtWidgets import QApplication

from sammie import core, model_paths
from sammie.matting import MaskSteeredMattingManager
from sammie.model_downloader import MODEL_GROUPS, MODEL_REGISTRY, ensure_models
from sammie.settings_manager import get_settings_manager


class FrameSteeredManager(MaskSteeredMattingManager):
    """Runs a mask-free model frame by frame over the in/out range, one object at a time."""

    BACKEND = ""
    LABEL = ""

    def __init__(self):
        super().__init__()
        self.model = None
        self.device = None

    # -- subclass hooks ---------------------------------------------------------------
    def _registry_keys(self):
        raise NotImplementedError

    def _build(self, device):
        """Return the loaded torch model on `device`."""
        raise NotImplementedError

    def _begin_object(self):
        """Called before each object's first frame (recurrent models reset state here)."""

    def _infer(self, rgb):
        """uint8 RGB crop (H, W, 3) -> float32 alpha (H, W) in [0, 1]."""
        raise NotImplementedError

    # -- loading --------------------------------------------------------------------------
    def load_matting_model(self, load_to_cpu=False, parent_window=None):
        if not ensure_models(self._registry_keys(), parent=parent_window, title=f"{self.LABEL} model"):
            return False
        device = self._prepare_device(load_to_cpu)
        try:
            self.model = self._build(device)
        except Exception as e:
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(parent_window, f"{self.LABEL} Failed to Load", f"{self.LABEL} could not be loaded:\n\n{e}")
            self.model = None
            return False
        self.device = device
        print(f"Loaded {self.LABEL} model to {device}")
        return True

    def unload_matting_model(self):
        self.model = None
        gc.collect()
        core.DeviceManager.clear_cache()
        print(f"Unloaded {self.LABEL} model")

    # -- running --------------------------------------------------------------------------
    @torch.inference_mode()
    def run_matting(self, points_list, parent_window, combined=False):
        if self.model is None:
            print(f"{self.LABEL} model not loaded")
            return 0
        core.DeviceManager.clear_cache()
        frame_count = core.VideoInfo.total_frames
        settings_mgr = get_settings_manager()
        display_update_frequency = settings_mgr.get_app_setting("display_update_frequency", 5)
        extension = core.get_frame_extension()

        start_frame, end_frame, frames_to_process = self._get_frame_range()
        print(f"Processing matting from frame {start_frame} to {end_frame} ({frames_to_process} frames)")

        object_ids = sorted(set(p["object_id"] for p in points_list if "object_id" in p))
        if not object_ids:
            print("No objects found for matting")
            return 0
        if combined and len(object_ids) > 1:
            combine_ids, object_ids = object_ids, [0]
        else:
            combine_ids = None

        os.makedirs(core.matting_dir, exist_ok=True)
        if combined:
            for frame_dirname in os.listdir(core.matting_dir):
                frame_dir = os.path.join(core.matting_dir, frame_dirname)
                if os.path.isdir(frame_dir):
                    for f in os.listdir(frame_dir):
                        if f != "0.png":
                            os.remove(os.path.join(frame_dir, f))

        first = cv2.imread(os.path.join(core.frames_dir, f"{start_frame:05d}.{extension}"))
        full_h, full_w = first.shape[:2] if first is not None else (core.VideoInfo.height, core.VideoInfo.width)

        total = len(object_ids) * frames_to_process
        progress_dialog, pbar = self._make_progress_dialog(parent_window, total)
        done = 0
        try:
            for object_id in object_ids:
                if progress_dialog.wasCanceled():
                    break
                pbar.set_description(f"Object {object_id}")
                progress_dialog.setLabelText(f"Object {object_id}: finding region of interest...")
                QApplication.processEvents()
                region = self._subject_region(start_frame, end_frame, object_id, combine_ids, full_w, full_h)
                if region is None:
                    print(f"Object {object_id}: no mask content in range, skipping")
                    done += frames_to_process
                    pbar.update(frames_to_process)
                    continue
                grow_px, sigma, crop = region
                cx1, cy1, cx2, cy2 = crop
                progress_dialog.setLabelText(f"Object {object_id}: matting with {self.LABEL}...")
                self._begin_object()

                for frame_num in range(start_frame, end_frame + 1):
                    if progress_dialog.wasCanceled():
                        break
                    frame = cv2.imread(os.path.join(core.frames_dir, f"{frame_num:05d}.{extension}"))
                    if frame is not None:
                        mask = self._load_mask(frame_num, object_id, combine_ids, (full_h, full_w))[cy1:cy2, cx1:cx2]
                        if np.any(mask > 127):
                            soft = self._soft_grown(mask, grow_px, sigma)
                            rgb = cv2.cvtColor(frame[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2RGB)
                            # These salient-object models need the real background to tell the
                            # subject from it: on black they matte the grown mask's own outline.
                            # So they see the plain crop, and the grown mask only clips the result.
                            premult = rgb
                            # These models set their own precision; Sammie's global float16
                            # autocast breaks BiRefNet's half-precision deformable convolutions.
                            with torch.autocast(self.device.type, enabled=False):
                                alpha = self._infer(premult) * soft
                        else:
                            alpha = np.zeros(mask.shape, np.float32)  # the object is not in this frame
                        self._write_matte(alpha, frame_num, object_id, crop, full_w, full_h)
                    done += 1
                    pbar.update(1)
                    progress_dialog.setValue(min(int(done * 100 / max(total, 1)), 99))
                    if frame_num % display_update_frequency == 0:
                        try:
                            parent_window.frame_slider.setValue(frame_num)
                        except Exception:
                            pass
                    QApplication.processEvents()
        finally:
            pbar.close()
            core.DeviceManager.clear_cache()

        if progress_dialog.wasCanceled():
            print("Matting cancelled")
            self.propagated = False
            progress_dialog.close()
            return 0
        progress_dialog.setValue(100)
        self.propagated = frame_count == frames_to_process
        print("Matting completed")
        self._notify("matting_complete")
        return 1

    # -- helpers ----------------------------------------------------------------------------
    def _to_tensor(self, rgb, size, mean, std):
        """Resize uint8 RGB to size (w, h) and normalise to a (1, 3, h, w) float tensor."""
        x = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA if size[0] < rgb.shape[1] else cv2.INTER_LINEAR)
        x = torch.from_numpy(x).to(self.device).permute(2, 0, 1).float().div(255.0)
        mean = torch.tensor(mean, device=self.device).view(3, 1, 1)
        std = torch.tensor(std, device=self.device).view(3, 1, 1)
        return ((x - mean) / std).unsqueeze(0)

    @staticmethod
    def _to_alpha(pred, shape):
        """(1, 1, h, w) prediction in [0, 1] -> float32 (H, W) at the crop size."""
        a = pred.squeeze().float().clamp(0, 1).cpu().numpy()
        return cv2.resize(a, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


# ---------------------------------------------------------------------------
# BiRefNet (MIT)
# ---------------------------------------------------------------------------


class BiRefNetManager(FrameSteeredManager):
    BACKEND = "BiRefNet"
    LABEL = "BiRefNet"
    KEY = "birefnet_matting"
    SIZE = 1024

    def _registry_keys(self):
        return [self.KEY]

    def _build(self, device):
        from safetensors.torch import load_file

        from sammie.birefnet.birefnet import BiRefNet

        model = BiRefNet()
        state = load_file(str(MODEL_REGISTRY[self.KEY].path))
        model.load_state_dict({k: v.float() for k, v in state.items()})
        self.half = torch.device(device).type == "cuda"
        model = model.to(device).eval()
        return model.half() if self.half else model

    def _infer(self, rgb):
        x = self._to_tensor(rgb, (self.SIZE, self.SIZE), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        pred = self.model(x.half() if self.half else x)[-1].sigmoid()
        return self._to_alpha(pred, rgb.shape)


class BiRefNetHRManager(BiRefNetManager):
    BACKEND = "BiRefNet HR"
    LABEL = "BiRefNet HR"
    KEY = "birefnet_hr_matting"
    SIZE = 2048


# ---------------------------------------------------------------------------
# MODNet (Apache-2.0), portraits
# ---------------------------------------------------------------------------


class MODNetManager(FrameSteeredManager):
    BACKEND = "MODNet"
    LABEL = "MODNet"
    REF_SIZE = 512

    def _registry_keys(self):
        return ["modnet_photographic"]

    def _build(self, device):
        from sammie.modnet.modnet import MODNet

        model = MODNet(backbone_pretrained=False)
        state = torch.load(str(MODEL_REGISTRY["modnet_photographic"].path), map_location="cpu", weights_only=True)
        model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
        return model.to(device).eval()

    def _infer(self, rgb):
        h, w = rgb.shape[:2]
        # MODNet's own sizing: scale the short side to 512 when the image is not already
        # around that size, then round down to multiples of 32.
        if max(h, w) < self.REF_SIZE or min(h, w) > self.REF_SIZE:
            if w >= h:
                rh, rw = self.REF_SIZE, int(w / h * self.REF_SIZE)
            else:
                rw, rh = self.REF_SIZE, int(h / w * self.REF_SIZE)
        else:
            rh, rw = h, w
        rh, rw = max(32, rh - rh % 32), max(32, rw - rw % 32)
        x = self._to_tensor(rgb, (rw, rh), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        _, _, matte = self.model(x, True)
        return self._to_alpha(matte, rgb.shape)


# ---------------------------------------------------------------------------
# Robust Video Matting (GPL-3.0), people, recurrent
# ---------------------------------------------------------------------------


class RVMManager(FrameSteeredManager):
    BACKEND = "RVM"
    LABEL = "RVM"
    VARIANT = "mobilenetv3"

    def _registry_keys(self):
        return [f"rvm_{self.VARIANT}"]

    def _build(self, device):
        from sammie.rvm.model import MattingNetwork

        model = MattingNetwork(self.VARIANT)
        model.load_state_dict(torch.load(str(MODEL_REGISTRY[f"rvm_{self.VARIANT}"].path),
                                         map_location="cpu", weights_only=True))
        return model.to(device).eval()

    def _begin_object(self):
        self.rec = [None] * 4

    def _infer(self, rgb):
        h, w = rgb.shape[:2]
        # RVM's guidance: about 0.25 for HD, 0.4 for 512 px; aim the coarse pass at ~256 px.
        ratio = float(min(1.0, max(0.1, 256 / min(h, w))))
        x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
        _, pha, *self.rec = self.model(x, *self.rec, downsample_ratio=ratio)
        return pha.squeeze().float().clamp(0, 1).cpu().numpy()


class RVMResNetManager(RVMManager):
    BACKEND = "RVM ResNet50"
    LABEL = "RVM ResNet50"
    VARIANT = "resnet50"


# ---------------------------------------------------------------------------
# RMBG-1.4 (BRIA, non-commercial)
# ---------------------------------------------------------------------------


def _load_bria_rmbg(code_path):
    """Build BriaRMBG from BRIA's downloaded briarmbg.py without transformers' remote-code
    loader (which no longer works with it): its two transformers imports are replaced by
    plain stand-ins before the file is run."""
    import types

    import torch.nn as nn

    with open(code_path, encoding="utf-8") as f:
        source = f.read()
    for line in ("from transformers import PreTrainedModel", "from .MyConfig import RMBGConfig"):
        if line not in source:
            raise RuntimeError(f"{code_path} is not the expected briarmbg.py ({line!r} not found)")
        source = source.replace(line, "")

    class RMBGConfig:
        def __init__(self, in_ch=3, out_ch=1, **_):
            self.in_ch, self.out_ch = in_ch, out_ch

    class PreTrainedModel(nn.Module):
        def __init__(self, config=None):
            super().__init__()

    module = types.ModuleType("briarmbg")
    module.__dict__.update(PreTrainedModel=PreTrainedModel, RMBGConfig=RMBGConfig)
    exec(compile(source, code_path, "exec"), module.__dict__)
    return module.BriaRMBG(RMBGConfig())


class RMBGManager(FrameSteeredManager):
    BACKEND = "RMBG-1.4"
    LABEL = "RMBG-1.4"
    SIZE = 1024

    def _registry_keys(self):
        return ["rmbg14"]

    def _build(self, device):
        from safetensors.torch import load_file

        files = {s.filename: s.path for s in MODEL_GROUPS["rmbg14"]}
        model = _load_bria_rmbg(str(files["briarmbg.py"]))
        model.load_state_dict(load_file(str(files["model.safetensors"])))
        return model.to(device).eval()

    def _infer(self, rgb):
        x = self._to_tensor(rgb, (self.SIZE, self.SIZE), (0.5, 0.5, 0.5), (1.0, 1.0, 1.0))
        out = self.model(x)
        pred = out[0][0] if isinstance(out, (list, tuple)) else out  # already a sigmoid
        return self._to_alpha(pred, rgb.shape)


MANAGERS = {m.BACKEND: m for m in (BiRefNetManager, BiRefNetHRManager, MODNetManager,
                                   RVMManager, RVMResNetManager, RMBGManager)}
