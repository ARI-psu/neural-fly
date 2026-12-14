"""NumPy implementation of the AM960 Neural-Fly representation and linear head."""

import json

import numpy as np


SCHEMA_VERSION = 1
LAYER_SIZES = (13, 50, 60, 50, 2)
FEATURES = ("vx_W", "vy_W", "vz_W", "qx", "qy", "qz", "qw",
            "pwm1", "pwm2", "pwm3", "pwm4", "pwm5", "pwm6")


def _finite(value, shape, name):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Expected finite {name} with shape {shape}")
    return array


def canonical_quaternion(quaternion):
    """Normalize xyzw and select the hemisphere used in AM960 training."""
    q = _finite(quaternion, (4,), "quaternion")
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Invalid quaternion norm")
    q = q / norm
    # At exactly 180 degrees, choose a unique sign for the antipodal pair too.
    pivot = q[3] if q[3] != 0 else q[np.argmax(np.abs(q[:3]))]
    return -q if pivot > 0 else q


def observation_features(velocity_body, quaternion_wb_xyzw, channels):
    """Rotate FLU body twist to ENU and format the first six RCOut channels."""
    v = _finite(velocity_body, (3,), "body linear velocity")
    q = canonical_quaternion(quaternion_wb_xyzw)
    pwm = _finite(channels[:6], (6,), "PWM channels")
    if np.any((pwm <= 0) | (pwm >= 65535)):
        raise ValueError("RCOut has an inactive or invalid motor channel")
    cross = 2.0 * np.cross(q[:3], v)
    world_v = v + q[3] * cross + np.cross(q[:3], cross)
    return np.concatenate((world_v, q, pwm / 1000.0))


class ResidualModel:
    """Predict world-frame residual acceleration from features in training units."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as artifact:
            self.metadata = json.loads(artifact["metadata"].item())
            fields = self.metadata
            if (fields.get("schema_version") != SCHEMA_VERSION or fields.get("unit") != "m/s^2"
                    or fields.get("frame_convention") != "ENU/FLU"
                    or fields.get("quaternion_hemisphere") != "w_nonpositive"
                    or tuple(fields.get("features", ())) != FEATURES or fields.get("pwm_scale") != 1000):
                raise ValueError("Incompatible Neural-Fly artifact conventions")
            self.layers = []
            for i, (source, target) in enumerate(zip(LAYER_SIZES, LAYER_SIZES[1:]), start=1):
                weight = _finite(artifact[f"weight{i}"], (target, source), f"layer {i} weights")
                bias = _finite(artifact[f"bias{i}"], (target,), f"layer {i} bias")
                self.layers.append((weight, bias))
            self.coefficients = _finite(artifact["coefficients"], (3, 3), "linear head")
            self.lower = _finite(artifact["feature_lower"], (13,), "feature lower bounds")
            self.upper = _finite(artifact["feature_upper"], (13,), "feature upper bounds")
        if np.any(self.lower > self.upper):
            raise ValueError("Invalid calibration feature bounds")

    def predict(self, features):
        value = np.asarray(features, dtype=np.float64)
        if value.ndim not in (1, 2) or value.shape[-1] != len(FEATURES) or not np.isfinite(value).all():
            raise ValueError("Expected finite 13-dimensional Neural-Fly features")
        for weight, bias in self.layers[:-1]:
            value = np.maximum(value @ weight.T + bias, 0.0)
        weight, bias = self.layers[-1]
        basis = value @ weight.T + bias
        residual = np.concatenate((basis, np.ones((*basis.shape[:-1], 1))), axis=-1) @ self.coefficients
        if not np.isfinite(residual).all():
            raise ValueError("Neural-Fly produced a non-finite residual")
        return residual

    def out_of_range(self, features):
        outside = np.flatnonzero((features < self.lower - 1e-9) | (features > self.upper + 1e-9))
        return tuple(FEATURES[i] for i in outside)
