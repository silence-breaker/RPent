---
name: turn_knob
tools: [turn_knob]
description: Turn a rotary knob or stove dial with adaptive height grasp and closed-loop rotation.
when_to_use: "stove or appliance knobs: robo.turn_knob"
pixel_input: Pass knob_point=[row, col] on the knob.
semantic_input: Pass knob description (or knob_point to override).
---
Turn a visible rotary knob or stove dial with adaptive height grasp and closed-loop wrist rotation.
Pass `knob_point=[row, col]` on the knob top in the calibrated agentview frame.
`direction='auto'` probes compliance and reverses if blocked; `'on'`/`'off'` prefer +yaw/-yaw with stop reversal; `'cw'`/`'ccw'` force direction.
