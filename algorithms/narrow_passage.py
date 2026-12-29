"""Local passage candidates and a latched three-point guide, from observations only."""

from dataclasses import dataclass

import numpy as np

from environment.simulator import Observation


@dataclass(frozen=True, eq=False, slots=True)
class Gate:
    posts: tuple
    points: np.ndarray  # entry, equal-clearance center, exit
    forward: np.ndarray
    half_gap: float

    def mask(self, xy, gaps):
        """Only relax free samples in the throat whose nearest obstacle is a post."""
        delta = xy - self.points[1]
        along = delta @ self.forward
        across = delta[..., 1] * self.forward[0] - delta[..., 0] * self.forward[1]
        post_gap = np.minimum(*(
            np.hypot(xy[..., 0] - x, xy[..., 1] - y) - r for x, y, r in self.posts
        ))
        return ((gaps >= 0) & (np.abs(across) <= self.half_gap)
                & (np.abs(along) <= max(p[2] for p in self.posts))
                & (post_gap <= gaps + 1e-12))


def _clearance(points, centers, radii):
    """Minimum signed distance over every closed link, including zero-length links."""
    d = np.diff(points, axis=0)
    offset = centers - points[:-1, None]
    length2 = np.sum(d * d, axis=1)[:, None]
    u = np.einsum("ijk,ik->ij", offset, d) / np.maximum(length2, 1e-16)
    delta = offset - np.clip(u, 0, 1)[..., None] * d[:, None]
    return float(np.min(np.hypot(delta[..., 0], delta[..., 1]) - radii))


def _gates(discs, goal, margin):
    """Enumerate static pairs with working room on both sides of the center."""
    if len(discs) < 2:
        return
    a = np.array(discs)
    centers, radii = a[:, :2], a[:, 2]
    i, j = np.triu_indices(len(a), 1)
    delta = centers[j] - centers[i]
    distances = np.hypot(delta[:, 0], delta[:, 1])
    room = (distances - radii[i] - radii[j]) / 2
    for k in np.flatnonzero((room >= .05) & (room < margin)):
        left, right = i[k], j[k]
        axis = delta[k] / distances[k]
        mid = centers[left] + axis * (radii[left] + room[k])
        normal = np.array([axis[1], -axis[0]])
        if normal @ (goal - mid) < 0:
            normal *= -1
        depth = max(radii[left], radii[right]) + .20
        if normal @ (goal - mid) <= depth:
            continue
        points = np.array([mid - normal * depth, mid, mid + normal * depth])
        if _clearance(points, centers, radii) >= .025:
            yield Gate((discs[left], discs[right]), points, normal, float(room[k]))


class PassageTracker:
    """Latch one nearby opening. Revalidate before steering or discounting costs."""

    def __init__(self, radius, margin, *, stall_steps=50, cooldown_steps=80):
        self.radius, self.margin = radius, margin
        self.stall_steps, self.cooldown_steps = stall_steps, cooldown_steps
        self._layout = None
        self._cooldown = {}
        self._step = 0
        self.gate = None
        self.event = "idle"
        self.clearance = None

    @property
    def stage(self):
        return "idle" if self.gate is None else ("entry", "center", "exit")[self._index]

    @property
    def target(self):
        return None if self.gate is None else tuple(self.gate.points[self._index])

    def _release(self, reason):
        self._cooldown[self.gate.posts] = self._step + self.cooldown_steps
        self.gate = self.clearance = None
        self.event = reason

    def _select(self, pos, goal, centers, radii):
        direction = goal - pos
        best = np.inf
        for gate in self._candidates:
            if gate.posts in self._cooldown:
                continue
            delta = gate.points[1] - pos
            ahead = delta @ gate.forward
            distance = np.linalg.norm(delta)
            # Ignore openings behind us, beyond local reach or on an unrelated wall.
            if not (0 < ahead and distance <= 3.5 and
                    direction @ gate.forward > .5 * np.linalg.norm(direction)):
                continue
            intercept = pos + direction * (ahead / (direction @ gate.forward))
            if np.min(np.linalg.norm(centers - intercept, axis=1) - radii) > self.margin:
                continue
            gap = _clearance(np.vstack((pos, gate.points)), centers, radii)
            if gap >= .025 and distance < best:
                best = distance
                self.gate, self.clearance = gate, gap
        if self.gate is not None:
            self._index, self._best = 0, np.inf
            # A newly visible opening can already surround the robot. Validate
            # a forward connection before skipping an entry point behind it.
            entry, mid, exit_point = self.gate.points
            normal = self.gate.forward
            lateral = (pos - mid) @ np.array([-normal[1], normal[0]])
            if (pos - entry) @ normal > 0 and abs(lateral) <= self.gate.half_gap:
                gap = _clearance(np.array([pos, mid, exit_point]), centers, radii)
                if gap >= .05:
                    self._index, self.clearance = 1, gap
            self.event = "selected"

    def update(self, obs: Observation):
        self._step += 1
        self.event = "idle"
        self._cooldown = {k: v for k, v in self._cooldown.items() if v > self._step}
        static = tuple(sorted((o.x, o.y, o.radius + self.radius) for o in obs.obstacles
                              if o.vx == o.vy == 0))
        layout = static, obs.goal
        pos = np.array([obs.robot.x, obs.robot.y])
        goal = np.asarray(obs.goal)
        if layout != self._layout:
            self._layout = layout
            self._candidates = tuple(_gates(static, goal, self.margin))
            if self.gate and not any(g.posts == self.gate.posts for g in self._candidates):
                return self._release("blocked")
        if not self._candidates:
            return None
        # Dynamic discs are never posts, but can veto the entire route immediately.
        discs = np.array([(o.x, o.y, o.radius + self.radius) for o in obs.obstacles])
        centers, radii = discs[:, :2], discs[:, 2]
        if self.gate is None:
            self._select(pos, goal, centers, radii)
            if self.gate is None:
                return None
        else:
            self.event = "held"
            self.clearance = _clearance(np.vstack((pos, self.gate.points[self._index:])),
                                        centers, radii)
            if self.clearance < .025:
                return self._release("blocked")

        points = self.gate.points
        distance = np.linalg.norm(pos - points[self._index])
        if self._index == 2 and (pos - points[2]) @ self.gate.forward >= -.15:
            return self._release("completed")
        if self._index < 2 and distance <= .45:
            # Cutting a corner is a new link. Never infer its safety from the two old ones.
            gap = _clearance(np.vstack((pos, points[self._index + 1:])), centers, radii)
            if gap >= .05:
                self._index += 1
                self.clearance, self._best = gap, np.inf
                distance = np.linalg.norm(pos - points[self._index])
                self.event = "advanced"
        if distance < self._best - .05:
            self._best, self._last_progress = distance, self._step
        elif self._step - self._last_progress >= self.stall_steps:
            return self._release("stalled")
        return self.target
