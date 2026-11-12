"""Sparse, chunked reward for RL fine-tuning of PlanT-Flow.

The route is split into chunks of `chunk_len` m of route progress; each chunk is one success/failure judgement:
  * failure (off-road, at-fault collision, red light, ... -> passed in by the env)  -> reward `fail_reward`, terminate
  * chunk not finished within timeout_factor x nominal time + timeout_slack         -> failure "timeout" (no freezing)
  * chunk finished -> reward = time multiplier m:
        T_ref = sum(d_i / v_limit_i)   time needed at exactly the allowed speed  (multiplier 1)
        rho   = T_ref / T_elapsed
        m     = rho if rho <= 1 (slower: inversely proportional to elapsed time) else 1 / rho (speeding on average)
        m    *= 1 - (fraction of chunk time above v_limit * (1 + speed_tol))   (instantaneous speeding)
Chunk ends are episode boundaries for advantage estimation (done=True, no bootstrapping across chunks).
Excused waiting (env passes excused=True): fully stopped (< 0.1 m/s; creeping is never excused, so a full stop always
beats inching forward) for a reason any policy would have to wait for --
red/yellow light with the stop line < 8 m ahead, stop sign (first 3 s), stopped lead vehicle < 10 m in the lane,
pedestrian on the path. Excused time counts neither in T_elapsed nor in the timeout; abs_timeout still bounds a chunk.
"""


class ChunkReward:
    def __init__(self, chunk_len=100.0, speed_tol=0.05, timeout_factor=4.0, timeout_slack=30.0, fail_reward=-1.0,
                 abs_timeout=300.0):
        self.chunk_len, self.speed_tol, self.abs_timeout = chunk_len, speed_tol, abs_timeout
        self.timeout_factor, self.timeout_slack, self.fail_reward = timeout_factor, timeout_slack, fail_reward
        self.reset()

    def reset(self):
        self.dist = self.t = self.t_ref = self.t_over = self.t_wall = 0.0
        self.v_ref = None  # allowed speed at chunk start, for the timeout

    def step(self, dt, progress, speed, speed_limit, failure=None, excused=False):
        """dt [s], progress = route progress this step [m] (projected on the route, not odometer),
        speed / speed_limit [m/s], failure = None or a reason string, excused = legitimate wait (see module doc).
        Returns (reward, chunk_done, terminated, info)."""
        if failure:
            self.reset()
            return self.fail_reward, True, True, {"failure": failure}
        if self.v_ref is None:
            self.v_ref = speed_limit
        self.dist += max(progress, 0.0)
        self.t_wall += dt
        if self.t_wall > self.abs_timeout:
            self.reset()
            return self.fail_reward, True, True, {"failure": "abs_timeout"}
        if excused:  # legitimate stop: not the policy's time
            return 0.0, False, False, {}
        self.t += dt
        self.t_ref += max(progress, 0.0) / speed_limit
        if speed > speed_limit * (1.0 + self.speed_tol):
            self.t_over += dt
        if self.t > self.timeout_factor * self.chunk_len / self.v_ref + self.timeout_slack:
            self.reset()
            return self.fail_reward, True, True, {"failure": "timeout"}
        if self.dist < self.chunk_len:
            return 0.0, False, False, {}
        rho = self.t_ref / self.t
        m = (rho if rho <= 1.0 else 1.0 / rho) * (1.0 - self.t_over / self.t)
        info = {"rho": rho, "overspeed_frac": self.t_over / self.t}
        self.reset()
        return m, True, False, info


if __name__ == "__main__":  # self-check: python rl_reward.py
    def drive(speed, limit=10.0, dt=0.05, failure_at=None, **kw):
        r, steps = ChunkReward(**kw), 0
        while True:
            fail = "collision" if failure_at is not None and steps == failure_at else None
            out = r.step(dt, speed * dt, speed, limit, fail)
            steps += 1
            if out[1]:
                return out

    assert abs(drive(10.0)[0] - 1.0) < 0.01                      # exactly at the limit -> 1
    assert abs(drive(5.0)[0] - 0.5) < 0.01                       # half the allowed speed -> 0.5
    assert drive(12.0)[0] < 0.05                                 # 20 % over the limit the whole chunk -> ~0
    assert abs(drive(10.4)[0] - 1 / 1.04) < 0.01                 # within the 5 % tolerance: only the 1/rho term
    assert drive(0.0)[:3] == (-1.0, True, True)                  # standing still -> timeout failure
    assert drive(10.0, failure_at=30)[:3] == (-1.0, True, True)  # collision -> failure, terminate
    # wait 10 s at a light, then speed 30 % over: average pace < limit, but the overspeed part is still penalised
    r, out = ChunkReward(), None
    for _ in range(200):
        out = r.step(0.05, 0.0, 0.0, 10.0)
    while not out[1]:
        out = r.step(0.05, 13.0 * 0.05, 13.0, 10.0)
    assert out[3]["rho"] < 1.0 and abs(out[0] - out[3]["rho"] * (1 - out[3]["overspeed_frac"])) < 1e-9 and out[0] < 0.6 * out[3]["rho"]
    # same 10 s red light, but the wait is excused -> only the driving part counts
    r, out = ChunkReward(), None
    for _ in range(200):
        out = r.step(0.05, 0.0, 0.0, 10.0, excused=True)
    while not out[1]:
        out = r.step(0.05, 10.0 * 0.05, 10.0, 10.0)
    assert abs(out[0] - 1.0) < 0.01                              # excused wait + driving at the limit -> 1
    r = ChunkReward(abs_timeout=20.0)                            # excused forever still ends at abs_timeout
    for _ in range(1000):
        out = r.step(0.05, 0.0, 0.0, 10.0, excused=True)
        if out[1]:
            break
    assert out[:3] == (-1.0, True, True) and out[3]["failure"] == "abs_timeout"
    print("rl_reward self-check OK")
