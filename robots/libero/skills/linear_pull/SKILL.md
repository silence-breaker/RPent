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
      For stacked drawers (top/middle/bottom), count visible drawer bars from top
      to bottom and pick the midpoint of the requested bar handle directly in cell 1
      (never run probe_depth, back_project, segment, or view_env_state first). If a
      single-step open task returns terminated=False because an unintended drawer opened,
      NEVER run probe_depth or back_project sweeps -- inspect agentview_high.png once if
      needed, close the opened drawer with robo.close_panel on its flat front face or
      bar handle, and immediately call robo.pull on the next bar handle.
      Use the default travel unless the task calls for a partial pull.

      If log.result reports phase == "release" with no error and substantial
      observed_travel_m on a multi-step task, the drawer is already open -- proceed
      directly to the next skill (e.g. robo.transfer) using the latest agentview frame
      without running back_project, probe_depth, or wrist sweeps.
    semantic_body: >-
      Describe the handle, for example 'horizontal handle on the middle drawer'.
      With Molmo connected, handle takes precedence over handle_point.
      Never run probe_depth or back_project sweeps before or after pull; confirm
      handle_point=[row, col] on the image if needed and retry directly.
  close_panel:
    description: Close a sliding drawer or panel by pushing its handle-bearing front face inward.
    pixel_input: >-
      Pass panel_point=[row, col] directly on the drawer's bar handle midpoint or
      flat front face (never a cabinet side wall), omitting face_point on the first call.
    semantic_input: Pass panel as a description of the sliding panel or drawer.
    body: >-
      If a drawer/panel is visibly open in agentview, call robo.close_panel immediately
      in cell 1 on its visible bar handle midpoint or flat handle-bearing front face
      (never a corner or side wall, omitting face_point on the first call) -- never run
      probe_depth, back_project, or segment beforehand to verify drawer height or ordering.
      If close_panel fails to approach/align, never run probe_depth or back_project sweeps --
      re-click the flat front face or bar handle midpoint directly and re-call close_panel.
      After closure on a multi-step task, inspect agentview_high.png at most once if needed
      and call the next skill (e.g. robo.transfer or robo.pull) directly without
      back_project/probe_depth/segment loops.
    semantic_body: >-
      Describe the panel, for example 'front of the top drawer'.
      Pass panel_point=[row, col] alone to retry.
---
Open or close a sliding drawer or panel using RGB-D front-plane estimation and closed-loop linear travel.
