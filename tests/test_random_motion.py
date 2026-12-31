"""random_motion.py: how far one random move goes."""

import pytest

from random_motion import limit_step


def test_without_a_step_only_the_range_counts():
    assert limit_step(0, 3, -10, 10) == 3
    assert limit_step(0, 30, -10, 10) == 10


@pytest.mark.parametrize("target,expected", [(1, 5), (3, 5), (7, 7), (20, 8), (-2, -5), (-30, -8)])
def test_a_move_is_between_the_smallest_and_the_largest_step(target, expected):
    assert limit_step(0, target, -45, 45, [5, 8]) == expected


def test_near_an_end_it_moves_the_other_way():
    assert limit_step(8, 9, -10, 10, [5, 8]) == 3          # +5 would pass 10
    assert limit_step(0, 0.0001, -3, 3, [5, 8]) == 3       # fits neither way: as far as it can


def test_a_wrong_step_is_left_out():
    assert limit_step(0, 3, -10, 10, [8, 5]) == 3
    assert limit_step(0, 3, -10, 10, ["x", 5]) == 3


def test_a_move_takes_the_time_of_a_head_turning_that_far():
    from random_motion import move_time
    assert move_time(20, None, 120) is None                        # constant speed
    t = move_time(20, [13.22, 1.27], 120)                         # peak 38.6 deg/s
    assert t == pytest.approx(1.875 * 20 / 38.62, rel=1e-3)
    assert move_time(20, [13.22, 1.27], 120, slower=0.5) == pytest.approx(2 * t, rel=1e-3)
    assert move_time(20, [13.22, 1.27], 10) == pytest.approx(1.875 * 20 / 10)   # max_speed caps it


def test_a_smooth_move_starts_and_ends_at_rest():
    from servo_controller import smooth
    assert smooth(0) == 0 and smooth(1) == 1 and smooth(0.5) == pytest.approx(0.5)
    d = 1e-4
    assert (smooth(d) - smooth(0)) / d < 0.01                      # no speed at the start
    assert (smooth(0.5 + d) - smooth(0.5)) / d == pytest.approx(1.875, rel=1e-2)


class _Cfg:
    def __init__(self, d):
        self.d = d

    def get(self, key):
        return self.d.get(key)


class _Group:
    def __init__(self, left):
        self.joints = {"head_pan": {}, "head_tilt": {}}
        self.left = left

    def command_left_ms(self, name, ms):
        return self.left.get(name, 0)


def test_states_tell_which_joints_wait_after_a_command():
    from random_motion import RandomMotion
    cfg = _Cfg({"servos.behavior": "random",
                "servos.random_groups": [{"name": "neck", "joints": ["head_pan", "head_tilt", "gone"]}]})
    rm = RandomMotion(_Group({"head_pan": 2100}), cfg)
    assert rm.states() == {"head_pan": "paused 3", "head_tilt": "random"}   # rounded up; unknown joint left out


def test_states_are_empty_unless_the_mode_is_random():
    from random_motion import RandomMotion
    cfg = _Cfg({"servos.behavior": "manual", "servos.random_groups": [{"name": "neck", "joints": ["head_pan"]}]})
    assert RandomMotion(_Group({}), cfg).states() == {}
