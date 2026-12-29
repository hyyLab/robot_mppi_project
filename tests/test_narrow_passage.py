"""Geometry, guidance memory and cost isolation for the opt-in passage aid."""

from dataclasses import replace

import numpy as np
import pytest

from algorithms.bara_mppi import BARALite
from algorithms.base import Rollout, clearance
from environment.obstacles import ObstacleState
from environment.robot import RobotParams, RobotState
from environment.simulator import Observation, Simulator


def tracker(**options):
    from algorithms.narrow_passage import PassageTracker
    return PassageTracker(.25, .38, **options)


def frame(x=0., y=0., extras=()):
    # Unequal inflated radii (.6 and .5), equal free space about (2, 0).
    posts = (ObstacleState(2, -.8, .35, 0, 0), ObstacleState(2, .7, .25, 0, 0))
    return Observation(RobotState(x, y), posts + extras, (5., 0.))


def lite(**options):
    return BARALite(RobotParams(), .05, np.random.default_rng(3),
                    horizon=20, num_samples=32, **options)


@pytest.mark.parametrize("angle", [0., 1.34, -2.1])
def test_transformed_unequal_posts_and_reversed_observations(angle):
    c, s = np.cos(angle), np.sin(angle)
    direction = np.array([c, s])
    origin = np.array([-7., 9.])
    matrix = np.array([[c, -s], [s, c]])
    objects = tuple(ObstacleState(*(origin + matrix @ (o.x, o.y)), o.radius, 0, 0)
                    for o in reversed(frame().obstacles))
    t = tracker()
    target = t.update(Observation(RobotState(*origin), objects, tuple(origin + 5 * direction)))
    before, middle, after = t.gate.points
    np.testing.assert_allclose(middle, origin + 2 * direction)
    np.testing.assert_allclose(before + after, 2 * middle)
    assert (after - middle) @ direction > .5
    assert t.gate.half_gap == pytest.approx(.2)
    assert t.clearance == pytest.approx(.2)
    assert t.stage == "entry"
    np.testing.assert_allclose(target, before)


@pytest.mark.parametrize("height,vx", [(.25, 0.), (.3, 0.), (1.6, 0.), (.7, .1)])
def test_overlap_tangent_wide_or_moving_pair_is_not_a_narrow_gate(height, vx):
    obs = frame()
    low, high = obs.obstacles
    assert tracker().update(replace(obs, obstacles=(low, replace(high, y=height, vx=vx)))) is None


@pytest.mark.parametrize("x", [.6, 1.2, 1.6, 2., 2.4, 2.8])
def test_other_observation_can_block_any_point_or_link(x):
    # At .6, 1.6 and 2.4 the guide points themselves are clear.
    extra = ObstacleState(x, 0, .025, -.1, 0)
    assert tracker().update(frame(extras=(extra,))) is None


@pytest.mark.parametrize("x", [1.85, 1.95])
def test_first_observation_inside_the_throat_does_not_send_robot_back(x):
    t = tracker()
    command = t.update(frame(x))
    assert command[0] > x and t.stage in ("center", "exit")
    assert t.clearance > 0


def test_phase_only_advances_and_does_not_chatter():
    t = tracker()
    target = t.update(frame())
    center, after = t.gate.points[1:]
    assert t.update(frame(*target)) == pytest.approx(center)
    assert t.stage == "center"
    assert t.update(frame(target[0] - .1)) == pytest.approx(center)
    assert t.update(frame(*center)) == pytest.approx(after)
    assert t.stage == "exit"
    assert t.update(frame(*after)) is None
    assert t.update(frame(2.7)) is None


def test_visible_alternative_does_not_displace_a_live_route_but_can_replace_a_failure():
    posts = tuple(ObstacleState(2., y, .25, 0., 0.) for y in (-1.4, 0., 1.4))
    first = replace(frame(y=-.2), obstacles=posts)
    other = replace(frame(y=.2), obstacles=posts)
    t = tracker(stall_steps=2)
    assert t.update(first)[1] < 0
    assert t.update(other)[1] < 0
    assert t.update(other) is None
    assert t.update(other)[1] > 0


def test_obstructed_corner_cut_keeps_the_entry_target():
    t = tracker()
    entry = t.update(frame())
    # Both links via entry clear this circle. A diagonal to the center clips it.
    obs = frame(1.2, .42, extras=(ObstacleState(1.60, .35, .02, .1, 0),))
    assert t.update(obs) == pytest.approx(entry)
    assert t.clearance > 0


def test_new_blocker_immediately_revokes_confirmed_route_and_barrier():
    t = tracker()
    t.update(frame())
    blocker = ObstacleState(2.4, 0., .02, .2, 0)
    assert t.update(frame(.2, extras=(blocker,))) is None
    assert t.gate is None and t.event == "blocked"
    assert t.update(frame(.2)) is None


def test_failed_route_cools_down_even_if_the_obstacle_order_changes():
    t = tracker(stall_steps=3, cooldown_steps=5)
    obs = frame()
    assert t.update(obs) is not None
    for _ in range(3):
        t.update(obs)
    assert t.event == "stalled" and t.gate is None
    reverse = replace(obs, obstacles=obs.obstacles[::-1])
    for _ in range(4):
        assert t.update(reverse) is None
    assert t.update(reverse) is not None


def test_two_off_switches_exactly_replay_lite_including_rng_and_warm_start():
    old = lite()
    off = lite(narrow_guidance=False, narrow_barrier=False)
    assert off.narrow is old.narrow is None
    for obs in [frame(), frame(1.3), frame(1.8), Simulator("E").reset(0)[0]]:
        assert off.plan(obs) == old.plan(obs)
        np.testing.assert_array_equal(old.mean, off.mean)
        assert off.rng.bit_generator.state == old.rng.bit_generator.state


def test_barrier_alone_changes_only_free_samples_in_confirmed_throat():
    base, local = lite(), lite(narrow_barrier=True)
    obs = frame()
    local.plan(obs)
    assert local.escape_target is None and local.narrow.gate is not None
    xy = np.array([[[2., 0.]], [[2., 1.35]], [[2., .21]], [[4., 0.]]])
    paths = Rollout(xy, np.zeros((4, 1)), np.zeros_like(xy))
    gaps = clearance(xy, obs.obstacles, base.dt, base.params.radius)
    original = base._costs(obs, paths, gaps)
    adjusted = local._costs(obs, paths, gaps)
    assert 0 < original[0] - adjusted[0] <= base.barrier_weight * (1 - .2 / .38)**2
    np.testing.assert_array_equal(adjusted[1:], original[1:])
    assert adjusted[2] > 90 and local.last_risk_result.upper[2] == 1


def test_guidance_alone_uses_a_feasible_command_and_original_soft_cost():
    p = lite(narrow_guidance=True)
    obs = frame()
    (v, w), _ = p.plan(obs)
    assert abs(v) <= .05 and abs(w) <= .1
    assert p.escape_target == pytest.approx(p.narrow.gate.points[0])
    xy = np.array([[[2., 0.]]])
    paths = Rollout(xy, np.zeros((1, 1)), np.zeros_like(xy))
    gaps = clearance(xy, obs.obstacles, p.dt, p.params.radius)
    np.testing.assert_allclose(p._costs(obs, paths, gaps),
                               lite()._costs(replace(obs, goal=p.escape_target), paths, gaps))


@pytest.mark.parametrize("name", ["narrow_guidance", "narrow_barrier"])
def test_switches_require_booleans(name):
    with pytest.raises(ValueError, match="boolean"):
        lite(**{name: 1})
