"""Shared velocity-error worlds with exact per-frame broad-phase rejection."""

import numpy as np
from scipy.spatial.distance import cdist


def shared_sampler(xy, obstacles, dt, radius, velocity_sigma, rng):
    """Each draw fixes the velocity of each moving obstacle for the whole horizon.

    A column represents the same world for every active trajectory. Different
    calls (including the final output check) draw independent batches.
    """
    times = dt * np.arange(1, xy.shape[1] + 1)

    def sample(indices, count):
        paths = xy[indices]
        hits = np.zeros((len(paths), count), dtype=bool)
        if not len(paths):
            return hits
        lo, hi = paths.min(axis=0), paths.max(axis=0)
        for obj in obstacles:
            reach = radius + obj.radius
            if (obj.vx == obj.vy == 0) or velocity_sigma == 0:
                dx = paths[:, :, 0] - (obj.x + times * obj.vx)
                dy = paths[:, :, 1] - (obj.y + times * obj.vy)
                hits |= (dx * dx + dy * dy < reach**2).any(axis=1, keepdims=True)
                continue

            velocity = rng.normal(0, velocity_sigma, (count, 2)) + (obj.vx, obj.vy)
            origin = np.array([obj.x, obj.y])
            # All times are positive. The componentwise extrema enclose every
            # sampled center. Skip only frames with disjoint expanded boxes.
            left = origin + times[:, None] * velocity.min(axis=0)
            right = origin + times[:, None] * velocity.max(axis=0)
            possible = ((left - hi <= reach) & (lo - right <= reach)).all(axis=1)
            for k in np.flatnonzero(possible):
                centers = origin + times[k] * velocity
                hits |= cdist(paths[:, k], centers, metric="sqeuclidean") < reach**2
        return hits

    return sample
