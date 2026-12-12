"""Example depth method: the sensor's depth, unchanged (the floor: no repair at all).
Copy this file to methods/depth/<your name>.py, replace the two functions, and run with REMAKE=plugin:<your name>."""


def load(settings):
    """Load your model once here (weights path, device, ... from `settings`) and return it."""
    return None


def run(model, bgr, depth_mm, K, mask):
    """Return the completed depth in millimetres, float32, the same size as depth_mm."""
    return depth_mm.copy()
