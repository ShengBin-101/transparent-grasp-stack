"""Plug-in methods: try another method for a pipeline step without writing ROS code.

A method is one file in methods/<slot>/ with two functions:
    load(settings) -> model         once, at start-up (settings: a dict from the launch setting plugin_settings)
    run(model, ...) -> result       per capture: plain numpy in, plain numpy out
stages/plugin.py serves the slot's pipeline service, reads the inputs, calls run(), checks the result against
pipeline/interfaces.py, writes the slot's usual file and records the run. Pick a method with a launch setting:
    depth slot:  REMAKE=plugin:<file name>   (e.g. PIPELINE=adapted REMAKE=plugin:sensor_passthrough rg-up)
Slots so far: depth. Each slot's folder says what run() takes and returns.
"""
