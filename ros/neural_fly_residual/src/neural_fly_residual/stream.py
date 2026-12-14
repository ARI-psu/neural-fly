"""Latest callback observations with local receipt age. The caller serializes access."""

from dataclasses import dataclass
from math import isfinite
from typing import Optional, Tuple

import numpy as np

from .model import observation_features


NS_PER_SECOND = 10**9


@dataclass(frozen=True)
class Estimate:
    residual: Optional[np.ndarray]
    reason: str
    odom_age: Optional[float] = None
    rc_age: Optional[float] = None
    outside: Tuple[str, ...] = ()


class ResidualStream:
    def __init__(self, model, max_odom_age, max_rc_age, reject_out_of_range):
        self.model = model
        limits = (max_odom_age, max_rc_age)
        if not all(isfinite(limit) and limit > 0 for limit in limits):
            raise ValueError("Source age limits must be finite and positive")
        self.max_odom_age, self.max_rc_age = (round(limit * NS_PER_SECOND) for limit in limits)
        self.reject_out_of_range = reject_out_of_range
        self.odom = None
        self.rc = None

    def add_odometry(self, received_ns, velocity, quaternion):
        self.odom = (received_ns, (velocity, quaternion))

    def add_rc_output(self, received_ns, channels):
        self.rc = (received_ns, tuple(channels[:6]))

    def estimate(self, now):
        odom = self.odom
        rc = self.rc
        if odom is None or rc is None:
            return Estimate(None, "Waiting for odometry and RCOut")
        odom_age_ns, rc_age_ns = now - odom[0], now - rc[0]
        ages = (odom_age_ns / NS_PER_SECOND, rc_age_ns / NS_PER_SECOND)
        if odom_age_ns > self.max_odom_age or rc_age_ns > self.max_rc_age:
            return Estimate(None, "Odometry or RCOut is stale", *ages)
        velocity, quaternion = odom[1]
        try:
            features = observation_features(velocity, quaternion, rc[1])
            outside = self.model.out_of_range(features)
            if outside and self.reject_out_of_range:
                return Estimate(None, "Outside calibration feature range", *ages, outside)
            residual = self.model.predict(features)
        except ValueError as error:
            return Estimate(None, str(error), *ages)
        reason = "Outside calibration feature range" if outside else "Residual available"
        return Estimate(residual, reason, *ages, outside)
