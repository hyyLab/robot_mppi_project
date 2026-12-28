"""Dynamic Window Approach with constant-command rollouts and moving circles."""

import numpy as np

from environment.robot import RobotParams, RobotState
from environment.simulator import Observation

from .base import PlanDebug, Planner, check_count, clearance, rollout


def dynamic_window(
    robot: RobotState, params: RobotParams, dt: float, v_samples: int, w_samples: int
) -> np.ndarray:
    """Cartesian grid over velocities reachable in one simulator step."""
    start = np.array([robot.v, robot.w])
    delta = dt * np.array([params.max_acc_v, params.max_acc_w])
    limit = np.array([params.max_v, params.max_w])
    lo = np.maximum(start - delta, -limit)
    hi = np.minimum(start + delta, limit)
    v = np.linspace(lo[0], hi[0], v_samples)
    w = np.linspace(lo[1], hi[1], w_samples)
    return np.stack(np.meshgrid(v, w), axis=-1).reshape(-1, 2)


class DWA(Planner):
    def __init__(
        self, robot_params: RobotParams, dt: float, rng: np.random.Generator,
        *, horizon: int = 40, v_samples: int = 9, w_samples: int = 17,
    ):
        super().__init__(robot_params, dt, rng)
        check_count(horizon, "horizon")
        check_count(v_samples, "v_samples", 2)
        check_count(w_samples, "w_samples", 2)
        self.horizon = horizon
        self.v_samples = v_samples
        self.w_samples = w_samples

    def plan(self, obs: Observation) -> tuple[tuple[float, float], PlanDebug]:
        robot = obs.robot
        grid = dynamic_window(robot, self.params, self.dt, self.v_samples, self.w_samples)
        controls = np.broadcast_to(grid[:, None, :], (len(grid), self.horizon, 2))
        paths = rollout(robot, controls, self.dt, self.params)
        gap = clearance(paths.xy, obs.obstacles, self.dt, self.params.radius).min(axis=1)
        if np.all(gap < 0):
            # A request for zero is projected to the strongest feasible braking
            # action. Re-evaluate its actual path even if zero was off the grid.
            brake = rollout(robot, np.zeros((1, self.horizon, 2)), self.dt, self.params)
            v, w = brake.controls[0, 0]
            best_gap = clearance(brake.xy, obs.obstacles, self.dt, self.params.radius).min()
        else:
            bearing = np.arctan2(obs.goal[1] - robot.y, obs.goal[0] - robot.x)
            alignment = np.cos(paths.heading[:, -1] - bearing)
            distance = np.linalg.norm(paths.xy[:, -1] - obs.goal, axis=1)
            speed = grid[:, 0] / self.params.max_v
            score = -distance + 0.55 * alignment + 0.65 * speed + 4.0 * np.minimum(gap, 0.3)
            score[gap < 0] = -np.inf
            best = np.argmax(score)
            v, w = grid[best]
            best_gap = gap[best]
        return (float(v), float(w)), PlanDebug(len(grid), float(best_gap))
