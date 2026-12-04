---
name: transfer
tools: [transfer]
required_services: [sam3_client]
description: >-
  Move a tabletop object (including tall bottles, cans, bowls, or boxes) into
  an open receptacle/drawer or onto a visible support or clear tabletop spot (plate, stove, cabinet top, or open table).
  Pass relation="on" for objects resting on top of a surface, and relation="in"
  for objects going inside an open container or drawer (automatic overhang horizontal entry).
when_to_use: "pick and place (including tall bottles, bowls, plates, baskets, stoves, cabinet tops, open drawers, and open tabletop spots): robo.transfer(observation, target=..., target_point=..., destination=..., destination_point=..., relation='in'|'on') (use short noun phrases like 'bowl' or 'open drawer' for target/destination)"
pixel_input: >-
  Pass target_point=[row, col] and destination (plus destination_point=[row, col]
  on the target surface or open drawer interior). Never run probe_depth, back_project,
  or segment grids to measure target or support heights before calling robo.transfer --
  pass visual [row, col] points directly and transfer measures 3D surface height and
  grasp geometry internally.
semantic_input: Describe target and destination.
tool_guides:
  transfer:
    body: >-
      Move a tabletop object (including tall bottles, cans, bowls, or boxes) into
      an open receptacle/drawer or onto a visible support or clear tabletop spot (plate, stove, cabinet top, or open table).
      Pass target_point=[row, col] on the target's visible surface in the supplied
      calibrated image, name the receiving object, and supply destination_point=[row, col]
      directly on the intended support surface, clear tabletop spot, or inside the open drawer/container. The
      skill handles narrow grasps, tall descents, overhang clearance, and placement checks.
      Never run probe_depth, back_project, or segment grids to measure target or support
      heights before calling robo.transfer -- pass visual [row, col] points directly and
      transfer measures 3D surface height and grasp geometry internally.

      When log.result.status is needs_continuation, read the current pose, aperture,
      phase and recovery. If descend stalls or poses.top_grasp landed on an occluding
      edge/fixture instead of the target, do NOT run back_project loops -- call
      robo.segment(prompt=..., step=...) once or pick an unoccluded center pixel on
      the target and immediately retry robo.transfer. Otherwise during approach or
      descent keep the gripper open, adjust with move_to or move_pose, and close only
      at a valid grasp; if held, keep gripper=1 and finish placement.
    semantic_body: >-
      Move a tabletop object (including tall bottles, cans, bowls, or boxes) into
      an open receptacle/drawer or onto a visible support or clear tabletop spot (plate, stove, cabinet top, or open table).
      Pass the current RGB-D observation and describe target and destination.
      Include appearance or spatial context needed to distinguish similar instances.
      The skill checks visual identity and measures the grasp and release using the
      referenced frame before moving. On needs_confirmation, attach candidate_artifact
      and continue with the confirmed target_point or destination_point in [row, col].

      When log.result.status is needs_continuation, read the current pose, aperture,
      phase and recovery; keep the gripper open on approach or keep gripper=1 if held.
---
Top-down and overhang-aware pick-and-place skill.
