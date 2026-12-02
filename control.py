"""Research simulation: all forces are normal force PER FINGER, in N."""
from dataclasses import dataclass, asdict
import math
import numpy as np


@dataclass(frozen=True)
class Plan:
    target_n: float
    required_n: float
    speed_mm_s: float
    feasible: bool
    reason: str


def plan_grasp(mass, mu, force_limit, uncertainty, base_speed=15., margin=1.2):
    values = (mass, mu, force_limit, uncertainty, base_speed, margin)
    if not all(math.isfinite(v) for v in values):
        raise ValueError('입력에 NaN 또는 무한대가 있습니다.')
    if mass <= 0 or mu <= 0 or force_limit <= 0 or uncertainty < 0 or base_speed <= 0 or margin < 1:
        raise ValueError('질량, 마찰계수, 힘 한계, 속도는 양수여야 합니다.')
    required = margin * mass * 9.81 / (2 * mu)
    feasible = required <= force_limit
    # Uncertainty slows approach; it never increases the commanded force.
    return Plan(required if feasible else 0., required,
                base_speed / (1 + 4 * uncertainty), feasible,
                '접촉 후 피드백 필요' if feasible else '필요 힘이 허용 상한을 초과하여 파지 보류')


def simulate(plan, limit, feedback=True, duration=5., dt=.02):
    if not math.isfinite(limit) or limit <= 0 or not 0 < dt <= .1 or not 0 < duration <= 60:
        raise ValueError('시뮬레이션 범위 오류')
    if plan.target_n > limit:
        raise ValueError('계획의 힘이 현재 상한보다 큽니다.')
    force = integral = previous_error = 0.
    rows = []
    contact_time = 5. / plan.speed_mm_s
    for t in np.arange(0, duration + dt / 2, dt):
        contact = bool(plan.feasible and t >= contact_time)
        target = plan.target_n if contact else 0.
        error = target - force
        if contact:
            raw = target
            if feedback:
                raw += .7 * error + .9 * integral + .015 * (error - previous_error) / dt
            command = float(np.clip(raw, 0, limit))
            if 0 < raw < limit:
                integral += error * dt
            # Synthetic first-order plant, 15% actuator gain error.
            force += dt / .18 * (.85 * command - force)
        else:
            command = 0.
        previous_error = error
        rows.append({'time_s': float(t), 'target_n': target, 'force_n': force,
                     'command_n': command, 'contact': contact})
    return rows


def snapshot(z, spread, plan, source):
    z, spread = np.asarray(z, float), np.asarray(spread, float)
    if z.shape != (3,) or spread.shape != (3,) or not np.isfinite(z).all() or not np.isfinite(spread).all() or (spread < 0).any():
        raise ValueError('예측값은 유한한 3채널이어야 합니다.')
    return {'z': z.tolist(), 'dispersion_z': spread.tolist(), 'plan': asdict(plan),
            'source': source, 'hardware_command': False}
