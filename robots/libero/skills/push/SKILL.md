---
name: push
tools: [push]
description: Push a loose tabletop object to a target region. Close-looped with obstacle clearance and visual re-centering.
when_to_use: "slide or push a tabletop object without lifting: robo.push"
pixel_input: >-
  Pass body_point=[row, col] and goal_point=[row, col] (plus optional
  body='...' object name for robust re-tracking across strokes). Place
  goal_point on the clear flat tabletop target region itself (for 'front
  of X', click the tabletop area directly in front of X, not on top of
  the raised appliance X). If status is needs_continuation, trust the
  returned body_pixel / latest agentview frame and re-call push directly.
semantic_input: Pass body and goal descriptions (or pixel points to override).
---
Push a visible tabletop object to a target region in a closed loop.
Automatically picks a clear wrist yaw, clears nearby obstacles, and re-aims
between strokes using fresh RGB-D observations. If status is
needs_continuation, inspect remaining_xy and re-call on the latest frame.
