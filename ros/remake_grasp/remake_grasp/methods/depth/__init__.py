"""Depth slot: a depth-completion method in ReMake's place (REMAKE=plugin:<file name>).

    load(settings) -> model
    run(model, bgr, depth_mm, K, mask) -> depth_mm
        bgr       (H, W, 3) uint8, the colour image (OpenCV's BGR order)
        depth_mm  (H, W) float32, the sensor's depth in millimetres, 0 = no reading
        K         (3, 3) float32, the colour camera's intrinsics
        mask      (H, W) bool, the transparent objects, grown by mask_dilate (5 px), as ReMake's network gets it
        returns   (H, W) float32 depth in millimetres (0 = unknown); only the part inside the mask is used

The plug-in node then does what ReMake's node does: it keeps the sensor's depth outside the (ungrown) mask and the
method's depth inside it (core/align.composite_depth), and writes remake_depth_mm.npy. So two methods compared this
way differ only in the method.
"""
