---
name: linear_pull
tools: [pull, close_panel]
description: Open or close a sliding drawer or panel along its measured surface normal.
when_to_use: "sliding drawers: robo.pull (open) / robo.close_panel (close)"
pixel_input: Pass handle_point=[row, col] on the requested handle.
semantic_input: Pass handle as a description of the requested handle and panel.
tool_guides:
  pull:
    description: >-
      Open a sliding panel by pulling its visible bar handle. Use the current
      calibrated agentview observation. A horizontal bar in the scene can appear
      steeply slanted in the image.
    pixel_input: Pass handle_point=[row, col] on the requested handle.
    semantic_input: Pass handle as a description of the requested handle and panel.
    body: >-
      Pass handle_point=[row, col] at the midpoint of the bar on the
      requested panel. Call pull in cell 1 directly on the requested bar handle
      (never run probe_depth, back_project, or view_env_state first); if a
      single-step open task returns terminated=False because the wrong drawer
      opened, close it with close_panel and pull the next handle. The skill
      fits the front plane and estimates the pull direction from depth.
      Use the default travel unless the task calls for a partial pull.

      If localization asks for a face_point, retry with a flat patch beside the
      handle on the same moving panel. If log.result reports phase == "release" with
      no error and substantial observed_travel_m on a multi-step task, the drawer is
      already open 鈥?proceed directly to the next skill (e.g. robo.transfer) using
      the latest agentview frame without running back_project, probe_depth, or wrist
      sweeps. Only inspect or recover with primitives when log.result contains an
      error or near-zero travel: check pose, aperture, stage and verified travel;
      during approach keep the gripper open and use move_to or move_pose to reach a
      clear contact pose before closing, continue a held pull with gripper=1, or
      re-localize on the current frame before regrasping if the grip was lost.
    semantic_body: >-
      Describe the handle, for example 'horizontal handle on the middle drawer'.
      With Molmo connected, handle takes precedence over handle_point.
      If localization needs another attempt, confirm the handle on the same
      frame, then pass handle_point=[row, col] alone.
      Use the default travel unless the task calls for a partial pull.

      If localization asks for a face_point, retry with a flat patch beside the
      handle on the same moving panel. If log.result reports phase == "release" with
      no error and substantial observed_travel_m on a multi-step task, the drawer is
      already open 鈥?proceed directly to the next skill (e.g. robo.transfer) using
      the latest agentview frame without running back_project, probe_depth, or wrist
      sweeps. Only inspect or recover with primitives when log.result contains an
      error or near-zero travel: check pose, aperture, stage and verified travel;
      during approach keep the gripper open and use move_to or move_pose to reach a
      clear contact pose before closing, continue a held pull with gripper=1, or
      re-localize on the current frame before regrasping if the grip was lost.
  close_panel:
    description: Close a sliding drawer or panel by pushing its handle-bearing front face inward.
    pixel_input: >-
      Pass panel_point=[row, col] directly on the drawer's bar handle or
      handle-bearing front face (never a cabinet side wall), omitting face_point on the first call.
    semantic_input: Pass panel as a description of the sliding panel or drawer.
    body: >-
      Pass panel_point=[row, col] directly on the open drawer's bar handle
      (or its handle-bearing front face adjacent to the handle 鈥?never a cabinet
      or drawer side wall), and omit face_point on the first call. Fits the
      front plane and pushes straight inward with automatic overhang clearance.
      If close_panel returns an approach error, never run probe_depth or back_project
      sweeps 鈥?re-click directly on the open drawer's bar handle midpoint (or call
      segment(prompt='drawer handle', step=0) and convert box=[x1,y1,x2,y2] to
      panel_point=[int((y1+y2)/2), int((x1+x2)/2)]) and re-call close_panel directly.
    semantic_body: >-
      Describe the panel, for example 'front of the top drawer'.
      Pass panel_point=[row, col] alone to retry.
---
Open or close a sliding drawer or panel using RGB-D front-plane estimation and closed-loop linear travel.
