"""One ROS 2 node per pipeline stage. Each provides the service /live_pipeline/<file name>, except plugin.py
(it serves the slot it fills, /live_pipeline/depth_remake) and segment_sam3.py (also segment_sam3_all)."""
