"""Geometry and reproducibility checks for the six benchmark families."""

from math import hypot

import pytest

from environment.scenarios import make_scenario


NAMES = ("open", "dense", "dynamic", "uncertain", "local_minima", "mixed")


@pytest.mark.parametrize("code, name", zip("ABCDEF", NAMES))
def test_names_and_seeded_geometry(code, name):
    scene = make_scenario(code, seed=24)
    assert scene == make_scenario(name, seed=24)
    assert scene.obstacles != make_scenario(name, seed=25).obstacles


@pytest.mark.parametrize("name", NAMES)
def test_initial_geometry(name):
    for seed in range(30):
        radius = (0.25, 0.4, 1.0)[seed % 3]
        scene = make_scenario(name, seed, robot_radius=radius)
        start = (scene.start.x, scene.start.y)
        assert start[0] < scene.goal[0]
        for obs in scene.obstacles:
            assert obs.radius <= obs.x <= 12 - obs.radius
            assert obs.radius <= obs.y <= 8 - obs.radius
            for x, y in (start, scene.goal):
                assert hypot(x - obs.x, y - obs.y) > obs.radius + radius


def test_open_and_dense_have_distinct_static_geometry():
    sparse = make_scenario("A", 42).obstacles
    dense = make_scenario("B", 42).obstacles
    assert 0 < len(sparse) <= 4 < len(dense)
    assert all(obs.motion == "static" for obs in sparse + dense)
    # Each vertical wall leaves a narrow passage for a 0.5 m diameter robot.
    walls = sorted({obs.x for obs in dense})
    assert len(walls) >= 2
    for x in walls:
        wall = sorted((obs for obs in dense if obs.x == x), key=lambda obs: obs.y)
        gaps = [b.y - a.y - a.radius - b.radius for a, b in zip(wall, wall[1:])]
        assert 0.5 < max(gaps) < 1.1


def test_concavity_opens_toward_start_and_blocks_straight_path():
    scene = make_scenario("E", 9)
    wall = scene.obstacles
    assert all(obs.motion == "static" for obs in wall)
    left, right = min(obs.x for obs in wall), max(obs.x for obs in wall)
    bottom, top = min(obs.y for obs in wall), max(obs.y for obs in wall)
    assert scene.start.x < left < right < scene.goal[0]
    assert bottom < scene.start.y < top
    assert all(obs.x == right or obs.y in (bottom, top) for obs in wall)
    assert sum(obs.y == top for obs in wall) >= 3
    assert sum(obs.y == bottom for obs in wall) >= 3
    assert any(obs.x == right and abs(obs.y - scene.start.y) < obs.radius for obs in wall)


def test_dynamic_uncertain_and_mixed_motion():
    dynamic = make_scenario("C", 5).obstacles
    uncertain = make_scenario("D", 5).obstacles
    mixed = make_scenario("F", 5).obstacles
    assert len(dynamic) > 1
    assert {obs.motion for obs in dynamic} == {"linear", "periodic"}
    assert {"sudden_turn", "random_turn", "random_accel"} <= {obs.motion for obs in uncertain}
    assert {"static", "linear", "random_turn"} <= {obs.motion for obs in mixed}
    assert all(hypot(obs.vx, obs.vy) > 0 for obs in dynamic + uncertain)


@pytest.mark.parametrize("radius", [0, -1, float("nan"), float("inf"), 100])
def test_invalid_or_impossible_radius(radius):
    with pytest.raises(ValueError):
        make_scenario("A", 0, robot_radius=radius)


def test_unknown_family():
    with pytest.raises(ValueError):
        make_scenario("unknown", 3)


@pytest.mark.parametrize("seed", [None, -1, True, 3.5])
def test_seed_must_be_a_nonnegative_integer(seed):
    with pytest.raises(ValueError):
        make_scenario("open", seed)


@pytest.mark.parametrize("radius", [True, None, "0.25"])
def test_radius_must_be_numeric(radius):
    with pytest.raises(ValueError):
        make_scenario("open", 4, radius)
