"""Single source of truth for table/workspace geometry and scene colours.

Leaf module: imported by sim/camera/perception/scenarios/verification/
intent/harness/types and benchmark smoke; imports nothing from roboarm, so it
cannot create cycles. Model/provider policy stays in settings.py;
data-contract dataclasses stay in types.py.
"""

from types import MappingProxyType

TABLE_Z_M = 0.625
WORKSPACE_ORIGIN_M = (0.15, -0.3)   # world metres of workspace cm (0, 0)
WORKSPACE_WIDTH_CM = 60.0           # x extent
WORKSPACE_HEIGHT_CM = 60.0          # y extent (matches TableSim.height_cm)
WORKSPACE_MAX_Z_CM = 30.0           # move/done z bound above table
CUBE_SIDE_CM = 5.0                  # footprint side of every scene cube (height is z);
                                    # single source for the sims and scenario spawn-validity
CUBE_SIDE_M = CUBE_SIDE_CM / 100    # the same side in metres (0.05)

COLORS = MappingProxyType({         # moved verbatim from sim.py:11-16
    "blue": ((0.08, 0.22, 0.9, 1), (30, 80, 235)),
    "red": ((0.9, 0.08, 0.05, 1), (235, 45, 40)),
    "green": ((0.05, 0.8, 0.12, 1), (30, 200, 70)),
    "yellow": ((0.95, 0.78, 0.05, 1), (240, 210, 25)),
})
COLOR_MATCH_MAX_SQDIST = 12000      # perception gate
