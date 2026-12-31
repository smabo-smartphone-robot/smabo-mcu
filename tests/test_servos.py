"""Joint angles → pulses: servo_controller.py on top of servo_pca9685.py."""

import pytest

import servo_pca9685
from conftest import defaults_at
from servo_controller import JointGroup
from servo_pca9685 import Servos


class Cfg:
    def get(self, path, default=None):
        return defaults_at(path, default)


def spec(**over):
    s = {"channel": 2, "min_angle": -90, "max_angle": 90, "min_us": 500, "max_us": 2500,
         "init_angle": 0, "max_speed": 0, "invert": False, "enabled": True}
    s.update(over)
    return s


def pulse_us(servos, channel):
    """The last pulse sent to a channel; None = output cut."""
    reg = 0x06 + 4 * channel
    data = [d for _, d in servos.pca.i2c.writes if d[0] == reg][-1]
    off = data[3] | data[4] << 8
    return None if off & 0x1000 else off / 4096 * 20000


@pytest.mark.parametrize("angle,us", [(-90, 500), (0, 1500), (45, 2000), (90, 2500), (200, 2500)])
def test_angle_becomes_a_pulse_within_the_limits(angle, us):
    servos = Servos(Cfg())
    JointGroup(servos, {"j": spec()}).set_angle_deg("j", angle)
    assert pulse_us(servos, 2) == pytest.approx(us, abs=3)


@pytest.mark.parametrize("angle,us", [(-10, 1389), (0, 1500), (1, 1511), (10, 1611), (30, 1611)])
def test_a_narrow_range_only_limits_the_joint(angle, us):
    """±10° moves the servo ±10° (not over the whole pulse range)."""
    servos = Servos(Cfg())
    JointGroup(servos, {"j": spec(min_angle=-10, max_angle=10)}).set_angle_deg("j", angle)
    assert pulse_us(servos, 2) == pytest.approx(us, abs=3)


@pytest.mark.parametrize("angle,us", [(-135, 500), (0, 1500), (27, 1700), (135, 2500), (200, 2500)])
def test_a_servo_that_turns_270_degrees(angle, us):
    """actuation_range says how far the servo turns over min_us … max_us."""
    servos = Servos(Cfg())
    joint = spec(min_angle=-180, max_angle=180, actuation_range=270)
    JointGroup(servos, {"j": joint}).set_angle_deg("j", angle)
    assert pulse_us(servos, 2) == pytest.approx(us, abs=3)


def test_invert_mirrors_around_the_middle_of_the_servo():
    servos = Servos(Cfg())
    JointGroup(servos, {"j": spec(min_angle=0, max_angle=60, invert=True)}).set_angle_deg("j", 30)
    assert pulse_us(servos, 2) == pytest.approx(1167, abs=3)     # -30°


def test_invert_mirrors_the_servo_but_not_the_reported_angle():
    servos = Servos(Cfg())
    group = JointGroup(servos, {"j": spec(invert=True)})
    group.set_angle_deg("j", 45)
    assert pulse_us(servos, 2) == pytest.approx(1000, abs=3)
    assert group.get_state()["j"] == pytest.approx(0.785, abs=1e-3)


def test_a_disabled_joint_is_let_go_and_ignores_commands():
    servos = Servos(Cfg())
    JointGroup(servos, {"j": spec(enabled=False)}).set_angle_deg("j", 45)
    assert pulse_us(servos, 2) is None


def test_the_joint_group_needs_only_write_and_off():
    """What another servo driver has to offer."""
    calls = []

    class Mine:
        def write(self, spec, angle):
            calls.append((spec["id"], angle))

        def off(self, spec):
            calls.append((spec["id"], None))

    group = JointGroup(Mine(), {"a": spec(id=7), "b": spec(id=8, enabled=False)})
    group.set_angle_deg("a", 120)
    assert calls == [(7, 0.0), (8, None), (7, 90)]


def test_a_missing_board_is_an_error_at_start_and_not_alive_later(monkeypatch):
    servos = Servos(Cfg())
    assert servos.alive() is True
    servos.pca.i2c.missing = True
    assert servos.alive() is False

    class NoBoard(servo_pca9685.I2C):
        def __init__(self, *a, **k):
            super().__init__()
            self.missing = True

    monkeypatch.setattr(servo_pca9685, "I2C", NoBoard)
    with pytest.raises(OSError):
        Servos(Cfg())


class _Rec:
    def __init__(self):
        self.calls = []

    def write(self, spec, angle):
        self.calls.append((spec["channel"], angle))

    def off(self, spec):
        self.calls.append((spec["channel"], None))


def test_a_velocity_joint_turns_at_the_speed_it_is_told_and_stops_on_its_own(monkeypatch):
    import servo_controller
    now = [0]
    monkeypatch.setattr(servo_controller, "_ticks_ms", lambda: now[0])
    rec = _Rec()
    group = JointGroup(rec, {"arm": spec(channel=1), "wheel": spec(channel=5, mode="velocity", max_speed=180)})
    assert "wheel" in group.spinners and "wheel" not in group.joints
    assert rec.calls[-1] == (5, 0.0)                      # starts stopped: the middle of the range
    group.set_velocity("wheel", 3.14159265 / 2)           # half of 180 deg/s
    assert rec.calls[-1] == (5, pytest.approx(45.0))
    group.set_velocity("wheel", -10)                      # beyond full speed
    assert rec.calls[-1] == (5, -90.0)
    now[0] = 400
    group._stop_idle_spinners(now[0])
    assert rec.calls[-1] == (5, -90.0)
    now[0] = 600                                          # no command for 0.5 s
    group._stop_idle_spinners(now[0])
    assert rec.calls[-1] == (5, 0.0)
    assert "wheel" not in group.get_state()


def test_hold_freezes_the_joints_until_released():
    rec = _Rec()
    group = JointGroup(rec, {"arm": spec(channel=1, max_speed=90), "wheel": spec(channel=5, mode="velocity")})
    group.set_velocity("wheel", 1.0)
    group.load_trajectory(["arm"], [{"positions": [1.0]}])
    group.hold()
    assert rec.calls[-1] == (5, 0.0) and group._traj_queue == []
    n = len(rec.calls)
    group.set_angle_deg("arm", 50)
    group.set_velocity("wheel", 1.0)
    group.load_trajectory(["arm"], [{"positions": [1.0]}])
    assert len(rec.calls) == n and group._traj_queue == []
    group.release()
    group.set_angle_deg("arm", 50)
    assert group._target["arm"] == 50


def test_a_range_beyond_the_servo_is_put_at_its_ends():
    """min_angle / max_angle are the user's limit within the servo's turn."""
    from config_rules import fit_servo_limits
    now = {"servos": {"joints": {"j": spec(), "w": spec(actuation_range=270)}}}
    out = fit_servo_limits({"servos": {"joints": {"j": {"min_angle": -120, "max_angle": 30}}}}, now)
    assert out["servos"]["joints"]["j"] == {"min_angle": -90, "max_angle": 30}
    out = fit_servo_limits({"servos": {"joints": {"w": {"min_angle": -120}}}}, now)
    assert out["servos"]["joints"]["w"] == {"min_angle": -120}            # within ±135°
    out = fit_servo_limits({"servos": {"joints": {"j": {"actuation_range": 60}}}}, now)
    assert out["servos"]["joints"]["j"] == {"actuation_range": 60, "min_angle": -30, "max_angle": 30}
    assert fit_servo_limits({"dc": {}}, now) == {"dc": {}}



def test_a_timed_move_speeds_up_and_slows_down(monkeypatch):
    import servo_controller
    monkeypatch.setattr(servo_controller, "_ticks_ms", lambda: 0)
    group = JointGroup(Servos(Cfg()), {"j": spec(max_speed=0)})
    group.set_angle_deg("j", 40, duration=1.0)
    where = []
    for t in (100, 500, 900, 1000):
        group._follow(t, 0.02)
        where.append(group._current["j"])
    assert where[0] == pytest.approx(40 * 0.00856, abs=0.01)      # slow at first
    assert where[1] == pytest.approx(20)                           # halfway at half time
    assert 40 - where[2] == pytest.approx(where[0], abs=0.01)      # slow at the end
    assert where[3] == 40 and "j" not in group._ease


def test_a_commanded_joint_is_told_apart_for_random_motion(monkeypatch):
    import servo_controller
    now = [1000]
    monkeypatch.setattr(servo_controller, "_ticks_ms", lambda: now[0])
    group = JointGroup(Servos(Cfg()), {"j": spec(), "k": spec()})
    group.load_trajectory(["j"], [{"positions": [0.1], "time_from_start": {"sec": 1}}])
    assert group.commanded_within("j", 3000) and not group.commanded_within("k", 3000)
    now[0] = 1000 + 1000 + 2999
    assert group.commanded_within("j", 3000)
    now[0] = 1000 + 1000 + 3000
    assert not group.commanded_within("j", 3000)
    assert group.command_left_ms("j", 3000) == 0 and group.command_left_ms("k", 3000) == 0
    now[0] = 1000 + 1000 + 1000
    assert group.command_left_ms("j", 3000) == 2000
