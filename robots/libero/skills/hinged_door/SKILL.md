---
name: hinged_door
tools: [hinged_door]
description: Open or close a side-hinged door using measured RGB-D door radius and closed-loop arc sweep.
when_to_use: "hinged doors (microwave, oven, fridge): robo.hinged_door"
pixel_input: Pass handle_point=[row, col] on the door handle (and optional door_point=[row, col]).
semantic_input: Pass target description (or handle_point to override).
---
Open or close a side-hinged appliance or cabinet door using measured RGB-D door radius and closed-loop arc sweep.
Pass `action='open'` to grasp the handle and sweep outward along an arc around the hinge, or `action='close'` to push the door face inward along its closing arc until stall or task termination.
