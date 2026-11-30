# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Contracts for linear pull geometry from calibrated pixels."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.libero.skills.linear_pull.tools import measure_pull_geometry


@pytest.mark.parametrize("yaw", [-75, 0, 34, 165])
@pytest.mark.parametrize("face_point", [[60, 75], None])
def test_linear_pull_follows_front_normal(
    yaw: float, face_point: list[int] | None
) -> None:
    row, col = np.mgrid[:100, :100]
    world = np.stack((col * 0.002, np.zeros_like(row), 1 + row * 0.002), axis=-1)
    world[55:66, 35:56, 1] = 0.027
    rotation = Rotation.from_euler("z", yaw, degrees=True)
    offset = np.array([0.22, -0.34, 0.01])
    measured = measure_pull_geometry(
        rotation.apply(world.reshape(-1, 3)).reshape(world.shape) + offset,
        [60, 45],
        face_point,
    )
    np.testing.assert_allclose(measured.axis, rotation.apply([0, 1, 0]), atol=1e-6)
    np.testing.assert_allclose(
        measured.handle, rotation.apply([0.09, 0.027, 1.12]) + offset
    )
    assert measured.protrusion == pytest.approx(0.027)


def test_linear_pull_rejects_a_flat_surface_without_a_handle() -> None:
    row, col = np.mgrid[:100, :100]
    world = np.stack((col * 0.002, np.zeros_like(row), 1 + row * 0.002), axis=-1)
    with pytest.raises(ValueError, match="Handle depth is inconsistent"):
        measure_pull_geometry(world, [60, 45], [60, 75])
