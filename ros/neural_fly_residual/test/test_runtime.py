import unittest
from pathlib import Path

import numpy as np

from neural_fly_residual.model import ResidualModel, observation_features
from neural_fly_residual.stream import NS_PER_SECOND, ResidualStream


ARTIFACT = Path(__file__).resolve().parents[1] / "models/am960_fixed_3hz.npz"
PWM = [1700] * 6
Q = (0, 0, 0, -1)


class RuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ResidualModel(ARTIFACT)

    def setUp(self):
        self.stream = ResidualStream(self.model, 0.10, 0.10, True)
        self.now = 10 * NS_PER_SECOND
        self.received = self.now - 20_000_000

    def add_odometry(self, velocity=(0, 0, 0), quaternion=Q):
        self.stream.add_odometry(self.received, velocity, quaternion)

    def add_pwm(self, pwm=PWM):
        self.stream.add_rc_output(self.received, pwm)

    def test_enu_rotation_pwm_and_quaternion_antipodes(self):
        s = np.sqrt(0.5)
        q = np.array([0, 0, s, s])
        result = observation_features([1, 0, 0], q, [1300, 1400, 1500, 1600, 1700, 1800, 65535])
        np.testing.assert_allclose(result[:3], [0, 1, 0], atol=1e-12)
        np.testing.assert_allclose(result[3:7], -q, atol=1e-12)
        np.testing.assert_allclose(result[7:], [1.3, 1.4, 1.5, 1.6, 1.7, 1.8])
        np.testing.assert_array_equal(result, observation_features([1, 0, 0], -q, [1300, 1400, 1500, 1600, 1700, 1800]))

    def test_model_accepts_identity_and_fixes_head_to_training_bound(self):
        x = observation_features([0., 0., 0.], Q, PWM)
        self.assertEqual(self.model.out_of_range(x), ())
        self.assertLessEqual(np.linalg.norm(self.model.coefficients), self.model.metadata["coefficient_norm_cap"] + 1e-12)
        np.testing.assert_allclose(self.model.predict(np.stack([x, x])), np.stack([self.model.predict(x)] * 2))

    def test_latest_callback_pair_and_local_receipt_timeout(self):
        self.add_odometry()
        self.assertIsNone(self.stream.estimate(self.now).residual)
        self.add_pwm([1600] * 6)
        self.add_pwm()
        estimate = self.stream.estimate(self.now)
        np.testing.assert_allclose(estimate.residual, self.model.predict(observation_features((0, 0, 0), Q, PWM)))
        self.assertAlmostEqual(estimate.rc_age, .02)
        self.assertIsNone(self.stream.estimate(self.now + NS_PER_SECOND).residual)

    def test_invalid_pwm_is_rejected(self):
        self.add_odometry()
        self.add_pwm([0, *PWM[1:]])
        self.assertIn("invalid motor channel", self.stream.estimate(self.now).reason)

    def test_outside_calibration_is_flagged_even_if_shadow_gate_is_disabled(self):
        self.add_pwm()
        self.add_odometry(velocity=(1.0, 0, 0))
        estimate = self.stream.estimate(self.now)
        self.assertIsNone(estimate.residual)
        self.assertIn("vx_W", estimate.outside)
        self.stream.reject_out_of_range = False
        shadow = self.stream.estimate(self.now)
        self.assertEqual(shadow.outside, estimate.outside)
        self.assertIsNotNone(shadow.residual)


if __name__ == "__main__":
    unittest.main()
