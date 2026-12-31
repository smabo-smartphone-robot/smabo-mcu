"""Group-based, lifelike random motion for servo joints.

Joints are arranged into named timing groups (cfg.servos.random_groups).
Within one group all joints fire at the same instant, each to an independent
target.  Groups run on completely independent timers so they drift apart
naturally.

Rather than jumping to a uniform-random absolute angle, each fire is usually a
subtle, slow drift (small gaussian step pulled back toward the joint's rest
angle) with an occasional quicker, larger "saccade".  Per-move speed varies
(slow drift vs fast glance) and hold times are mostly short with the odd long
settle, so the result reads as organic rather than mechanical.

Config is re-read on every iteration, so these values are hot-reloadable
without restarting the task:
  - behavior (manual ↔ random switch takes effect on the next tick)
  - interval  (new range applies after the current sleep expires)
  - joint membership changes (takes effect on the next fire)

Adding or removing *groups* requires restarting the servos subsystem because
each group maps to its own asyncio task.
"""

import random

from compat import asyncio



def limit_step(cur, target, lo, hi, step=None):
    """Where a joint at ``cur`` goes instead of ``target``: within ``lo`` … ``hi``,
    and, with ``step`` (the group's ``[min, max]`` degrees for one move), moved
    by at least ``min`` and at most ``max``. Near an end, where the step does not
    fit that way, it moves the other way; where it fits neither way, as far as it can."""
    if isinstance(step, (list, tuple)) and len(step) == 2:
        try:
            s_lo, s_hi = abs(float(step[0])), abs(float(step[1]))
        except (TypeError, ValueError):
            s_lo = s_hi = None
        if s_lo is not None and s_lo <= s_hi:
            d = target - cur
            sign = 1.0 if d > 0 or (d == 0 and random.random() < 0.5) else -1.0
            size = min(max(abs(d), s_lo), s_hi)
            if not lo <= cur + sign * size <= hi and lo <= cur - sign * size <= hi:
                sign = -sign
            target = cur + sign * size
    return min(max(target, lo), hi)


def move_time(amplitude, main_sequence, max_speed, slower=1.0):
    """Seconds for one smooth move of ``amplitude`` degrees, or None to move at a
    constant speed (no ``main_sequence``). ``main_sequence`` is ``[a, b]``: the
    peak speed is ``a + b × amplitude`` deg/s, as a head's (about 13 + 1.27 ×
    amplitude), times ``slower`` for a drift, and at most ``max_speed``. The
    move speeds up and slows down (servo_controller.smooth), so it takes
    1.875 × amplitude / peak."""
    if not (isinstance(main_sequence, (list, tuple)) and len(main_sequence) == 2):
        return None
    try:
        a, b = float(main_sequence[0]), float(main_sequence[1])
    except (TypeError, ValueError):
        return None
    peak = (a + b * amplitude) * slower
    if max_speed > 0:
        peak = min(peak, max_speed)
    if peak <= 0 or amplitude <= 0:
        return 0.02
    return 1.875 * amplitude / peak

class RandomMotion:
    """Manages per-group random motion tasks on top of a JointGroup."""

    def __init__(self, joint_group, cfg):
        """Bind to the servo :class:`JointGroup` and shared config.

        Parameters
        ----------
        joint_group : servo_controller.JointGroup
            The JointGroup whose joints will be moved.
        cfg : config.Config
            The shared config instance (re-read live every iteration).
        """
        self.group = joint_group   # JointGroup instance
        self.cfg = cfg
        self._pos = {}             # joint -> last target angle (random walk)

    # -- config helpers (always fresh) ------------------------------------
    def _behavior(self):
        """Return the current servo behaviour.

        Returns
        -------
        str
            Either ``"manual"`` or ``"random"``.
        """
        return self.cfg.get("servos.behavior")

    def _group_cfg(self, name):
        """Look up the live config for a named random group.

        Parameters
        ----------
        name : str
            The group's ``name`` field.

        Returns
        -------
        dict or None
            The matching group config, or ``None`` if no such group exists.
        """
        for g in (self.cfg.get("servos.random_groups") or []):
            if g.get("name") == name:
                return g
        return None

    # -- helpers ----------------------------------------------------------
    def _gauss(self, sigma):
        """Approximate a normal sample ~N(0, sigma).

        MicroPython's ``random`` has no ``gauss``; the sum of 12 uniforms minus
        6 is ~N(0, 1) (central-limit), scaled by ``sigma``.

        Parameters
        ----------
        sigma : float
            Standard deviation.

        Returns
        -------
        float
            A pseudo-normal sample.
        """
        s = 0.0
        for _ in range(12):
            s += random.random()
        return (s - 6.0) * sigma

    def states(self):
        """Who moves each joint of the random groups now, for /diagnostics.

        Returns
        -------
        dict
            joint name -> ``"random"`` (random motion moves it) or
            ``"paused <s>"`` (it was commanded; random motion takes it again
            in ``<s>`` seconds, rounded up). Empty unless the mode is random.
        """
        out = {}
        if self._behavior() != "random":
            return out
        left_of = getattr(self.group, "command_left_ms", None)
        for g in (self.cfg.get("servos.random_groups") or []):
            pause_ms = int(self._gp(g, "pause_on_command", 3.0) * 1000)
            for jname in (g.get("joints") or []):
                if jname not in self.group.joints:
                    continue
                left = left_of(jname, pause_ms) if left_of is not None else 0
                out[jname] = "paused %d" % ((left + 999) // 1000) if left > 0 else "random"
        return out

    def _gp(self, g, key, default):
        """Read a numeric per-group tuning parameter, or a default.

        Parameters
        ----------
        g : dict
            The random-group config.
        key : str
            Parameter name.
        default : float
            Value used when missing or non-numeric.

        Returns
        -------
        float
            The parameter value.
        """
        v = g.get(key, default)
        try:
            return float(v)
        except (TypeError, ValueError):
            return default

    def _center(self, spec):
        """The joint's rest angle: ``init_angle`` if in range, else the midpoint.

        Parameters
        ----------
        spec : dict
            Servo spec (``min_angle``/``max_angle``/``init_angle``).

        Returns
        -------
        float
            The rest/centre angle in degrees.
        """
        lo, hi = spec["min_angle"], spec["max_angle"]
        c = spec.get("init_angle", 0)
        if c < lo or c > hi:
            c = (lo + hi) / 2.0
        return c

    # -- per-group coroutine ----------------------------------------------
    async def run_group(self, group_name):
        """Run a lifelike random-motion loop for one group.

        Most ticks are subtle, mean-reverting drifts (slow, near the rest
        angle); occasionally a quicker, larger "saccade" glances elsewhere.
        Hold times are usually short but sometimes long (settling), so the
        motion reads as organic rather than mechanical. Joints in a group still
        fire on the same tick, each to its own independent angle.

        Parameters
        ----------
        group_name : str
            The name of the random group this task drives.

        Returns
        -------
        None
            Never returns (cancelled when the servo subsystem restarts).
        """
        while True:
            g = self._group_cfg(group_name)

            if g is None or self._behavior() != "random":
                await asyncio.sleep_ms(200)
                continue

            # Per-group tuning (all optional, hot-reloadable, with defaults).
            saccade_prob = self._gp(g, "saccade_prob", 0.18)
            drift_frac   = self._gp(g, "drift", 0.07)
            center_pull  = self._gp(g, "center_pull", 0.12)
            drift_speed  = self._gp(g, "drift_speed", 0.4)
            long_prob    = self._gp(g, "long_pause_prob", 0.22)
            # how much of the range a glance may look over, around the rest angle
            spread       = self._gp(g, "saccade_spread", 0.76)
            # a joint commanded from outside (vision, the Servo tab) is left
            # alone this long after the last command (s)
            pause        = self._gp(g, "pause_on_command", 3.0)

            saccade = random.random() < saccade_prob   # quick, larger glance

            # Fire all joints in the group at the same moment.
            for jname in (g.get("joints") or []):
                spec = self.group.joints.get(jname)
                if spec is None:
                    continue
                commanded = getattr(self.group, "commanded_within", None)
                if commanded is not None and commanded(jname, int(pause * 1000)):
                    # resume from where the commands left it
                    self._pos.pop(jname, None)
                    cur_now = getattr(self.group, "_current", {}).get(jname)
                    if cur_now is not None:
                        self._pos[jname] = cur_now
                    continue
                lo, hi = spec["min_angle"], spec["max_angle"]
                span = hi - lo
                if span <= 0:
                    continue
                center = self._center(spec)
                cur = self._pos.get(jname, center)

                base = spec.get("max_speed", 0)
                if base <= 0:
                    base = 120.0   # smooth default when configured "instant"

                if saccade:
                    # Larger move within a comfortable sub-range, at full speed.
                    half = span * spread / 2.0
                    target = random.uniform(center - half, center + half)
                    speed = base
                else:
                    # Subtle drift: small gaussian step pulled toward centre.
                    target = (cur
                              + self._gauss(span * drift_frac)
                              + center_pull * (center - cur)
                              + random.uniform(-1.0, 1.0) * span * 0.01)
                    speed = base * drift_speed * random.uniform(0.7, 1.0)

                step = g.get("step")
                if isinstance(step, dict):          # per joint
                    step = step.get(jname)
                target = limit_step(cur, target, lo, hi, step)

                self._pos[jname] = target
                ms = g.get("main_sequence")
                duration = move_time(abs(target - cur), ms, base, 1.0 if saccade else drift_speed)
                if duration is None:
                    self.group.set_angle_deg(jname, target, speed=speed)
                else:
                    self.group.set_angle_deg(jname, target, duration=duration)

            # Hold: usually short; glance again sooner after a saccade, and now
            # and then hold for a longer, natural settle.
            lo_t, hi_t = g.get("interval") or [1.0, 3.0]
            t = random.uniform(lo_t, hi_t)
            if saccade:
                t *= 0.6
            elif random.random() < long_prob:
                t *= random.uniform(1.8, 3.5)
            await asyncio.sleep(t)
