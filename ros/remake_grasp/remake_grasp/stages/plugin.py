"""A pipeline step filled by a plug-in method (methods/<slot>/<method>.py) instead of a built-in node.

    /live_pipeline/depth_remake   slot depth: rgb.png, depth_aligned_mm.npy, color_intrinsics.npy,
                                  depth_coverage.npy, the mask (mask_name) -> remake_depth_mm.npy

It serves the same service and writes the same file as the built-in node of that slot, so the chain and the
following stages run unchanged, and the run record names the method. Started by the launch files when a slot's
setting is plugin:<method>, e.g. REMAKE=plugin:sensor_passthrough (methods/__init__.py).
Depth slot: the method gets the mask grown by mask_dilate, and its depth is pasted inside the ungrown mask onto the
sensor's depth with the same rules as stages/depth_remake.py (core/align.composite_depth).
"""
import importlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
from rclpy.node import Node
from std_srvs.srv import Trigger

from remake_grasp.core.align import composite_depth
from remake_grasp.pipeline import interfaces
from remake_grasp.pipeline.common import LIVE_DIR, declare, record_stage, run_node, save_preview

SLOTS = {"depth": "depth_remake"}   # slot -> the pipeline service (stage) it fills


class PluginNode(Node):
    def __init__(self):
        super().__init__("plugin_step")
        p = declare(self, live_dir=str(LIVE_DIR), slot="depth", method="sensor_passthrough", settings="{}",
                    mask_name="seg_masks.npy", mask_dilate=5, fill_holes=False)
        if p["slot"] not in SLOTS:
            raise RuntimeError(f"slot:={p['slot']!r}; use {' or '.join(SLOTS)}")
        self.live_dir, self.slot, self.stage = Path(p["live_dir"]), p["slot"], SLOTS[p["slot"]]
        self.method_name, self.settings = p["method"], json.loads(p["settings"] or "{}")
        self.mask_name, self.mask_dilate, self.fill_holes = p["mask_name"], int(p["mask_dilate"]), bool(p["fill_holes"])
        self.method = importlib.import_module(f"remake_grasp.methods.{self.slot}.{self.method_name}")
        t0 = time.time()
        self.model = self.method.load(self.settings)
        self.get_logger().info(f"{self.slot} method {self.method_name} ready in {time.time() - t0:.1f}s")
        self.create_service(Trigger, f"/live_pipeline/{self.stage}", self._handle)

    def _depth(self):
        """Run the depth method on the live frame and paste its depth inside the mask -> (depth_mm, mask fraction)."""
        d = self.live_dir
        bgr = interfaces.load(d / "rgb.png")
        depth_mm = np.nan_to_num(interfaces.load(d / "depth_aligned_mm.npy").astype(np.float32))
        K = interfaces.load(d / "color_intrinsics.npy").astype(np.float32)
        coverage = interfaces.load(d / "depth_coverage.npy").astype(bool) if (d / "depth_coverage.npy").exists() else None
        if not (d / self.mask_name).exists():
            raise FileNotFoundError(f"{self.mask_name} not found: run the mask stage first")
        m = interfaces.load(d / self.mask_name)
        tight = (m > 0) if m.ndim == 2 else (m.sum(axis=0) > 0)
        grown = tight
        if self.mask_dilate > 0:
            k = np.ones((2 * self.mask_dilate + 1,) * 2, np.uint8)
            grown = cv2.dilate(tight.astype(np.uint8), k).astype(bool)
        out = self.method.run(self.model, bgr, depth_mm, K, grown)
        problems = interfaces.check_file("remake_depth_mm.npy", out, depth_mm.shape)
        if problems:
            raise ValueError(f"method {self.method_name} returned depth that does not fit: " + "; ".join(problems))
        out, _ = composite_depth(out, depth_mm, tight, valid_region=coverage, fill_holes=self.fill_holes)
        return out, float(grown.mean())

    def _handle(self, request, response):
        try:
            t0 = time.time()
            depth, mask_frac = self._depth()
            np.save(self.live_dir / "remake_depth_mm.npy", depth)
            save_preview(self.live_dir / "remake_depth_vis.png", depth, f"plugin:{self.method_name}")
            secs = time.time() - t0
            record_stage(self.live_dir, self.stage,
                         {"model": f"plugin:{self.method_name}", "slot": self.slot, "settings": self.settings,
                          "mask_name": self.mask_name, "mask_dilate_px": self.mask_dilate, "fill_holes": self.fill_holes},
                         seconds=secs, extra={"mask_frac": mask_frac})
            msg = f"{self.stage} (plugin:{self.method_name}) ok in {secs:.2f}s"
            self.get_logger().info(msg)
            response.success, response.message = True, msg
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f"{self.stage} (plugin:{self.method_name}) failed: {e}")
            response.success, response.message = False, str(e)
        return response


def main():
    run_node(PluginNode)


if __name__ == "__main__":
    main()
