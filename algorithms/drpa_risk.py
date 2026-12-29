"""Fixed-budget comparison combining DRPA guidance and RiskMPPI scoring."""

import numpy as np

from environment.robot import RobotParams

from .drpa_mppi import DRPAMPPI
from .risk_mppi import RiskMPPI


class DRPARisk64(RiskMPPI, DRPAMPPI):
    """Run DRPA guidance before sampling and add risk to its guided cost.

    RiskMPPI._costs delegates to DRPAMPPI._costs via super(). Its separate
    output check therefore also uses 64 fresh worlds after the MPPI update.
    """

    def __init__(
        self, robot_params: RobotParams, dt: float, rng: np.random.Generator,
        *, risk_rng: np.random.Generator | None = None, **kwargs,
    ):
        if risk_rng is None:
            risk_rng = rng.spawn(1)[0]
        super().__init__(
            robot_params, dt, rng, risk_rng=risk_rng, mc_samples=64,
            escape_enabled=True, adaptive_exploration=False, **kwargs,
        )
