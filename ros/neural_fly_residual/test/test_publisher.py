"""Smoke-test the ROS-facing callbacks with a clock and message test double."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


PACKAGE = Path(__file__).resolve().parents[1]
NANOSECONDS = 10**9


class Stamp:
    def __init__(self, ns):
        self.ns = ns

    def to_nsec(self):
        return self.ns


class Vector3Stamped:
    def __init__(self):
        self.header = SimpleNamespace()
        self.vector = SimpleNamespace()


class DiagnosticArray:
    def __init__(self):
        self.header = SimpleNamespace()
        self.status = []


class DiagnosticStatus:
    OK, WARN = 0, 1

    def __init__(self):
        self.values = []


class PublisherTest(unittest.TestCase):
    def test_ignores_input_header_labels_and_pauses_on_local_staleness(self):
        self.now = Stamp(10 * NANOSECONDS)
        self.receipt_now_ns = 50 * NANOSECONDS
        published = {}

        def publisher(topic, msg_type, **_):
            published[topic] = []

            def emit(message):
                self.assertIsInstance(message, msg_type)
                published[topic].append(message)

            return SimpleNamespace(publish=emit)

        def parameter(name, default=None):
            return str(PACKAGE / "models/am960_fixed_3hz.npz") if name == "~model_path" else default

        rospy = ModuleType("rospy")
        rospy.get_param = parameter
        rospy.Time = SimpleNamespace(now=lambda: self.now)
        rospy.Duration = SimpleNamespace(from_sec=lambda value: value)
        rospy.Publisher = publisher
        rospy.Subscriber = rospy.Timer = rospy.loginfo = lambda *args, **kwargs: None
        rospy.get_name = lambda: "/uav1/neural_fly/residual_node"
        modules = {"rospy": rospy}
        for parent, types in (("geometry_msgs", {"Vector3Stamped": Vector3Stamped}),
                              ("diagnostic_msgs", {"DiagnosticArray": DiagnosticArray,
                                                   "DiagnosticStatus": DiagnosticStatus, "KeyValue": lambda *x: x}),
                              ("mavros_msgs", {"RCOut": object}), ("nav_msgs", {"Odometry": object})):
            modules[parent] = ModuleType(parent)
            msg = ModuleType(parent + ".msg")
            vars(msg).update(types)
            modules[parent + ".msg"] = msg

        with patch.dict(sys.modules, modules):
            spec = importlib.util.spec_from_file_location("residual_node", PACKAGE / "scripts/residual_node.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.monotonic_ns = lambda: self.receipt_now_ns
            node = module.ResidualNode()
            node.publish(None)
            self.assertEqual(published["residual_accel"], [])
            self.assertEqual(published["status"][-1].status[0].level, DiagnosticStatus.WARN)

            # The input clocks and frame names differ from the publisher's labels.
            header = SimpleNamespace(stamp=Stamp(self.now.ns + 200 * NANOSECONDS), frame_id="mocap_world")
            twist = SimpleNamespace(twist=SimpleNamespace(linear=SimpleNamespace(x=0, y=0, z=0)))
            pose = SimpleNamespace(pose=SimpleNamespace(orientation=SimpleNamespace(x=0, y=0, z=0, w=1)))
            node.receive_odometry(SimpleNamespace(header=header, child_frame_id="", pose=pose, twist=twist))
            node.receive_rc_out(SimpleNamespace(header=SimpleNamespace(stamp=Stamp(0)), channels=[1700] * 6))
            node.publish(None)
            message, = published["residual_accel"]
            self.assertEqual(message.header.frame_id, "uav1/map")
            self.assertEqual(message.header.stamp.to_nsec(), self.now.to_nsec())
            self.assertEqual(published["status"][-1].status[0].level, DiagnosticStatus.OK)

            self.now = Stamp(self.now.ns - 3 * NANOSECONDS)
            self.receipt_now_ns += 20_000_000
            node.publish(None)
            self.assertEqual(len(published["residual_accel"]), 2)
            self.assertEqual(published["residual_accel"][-1].header.stamp.to_nsec(), self.now.to_nsec())

            self.receipt_now_ns += 200_000_000
            node.publish(None)
            self.assertEqual(len(published["residual_accel"]), 2)
            self.assertIn("stale", published["status"][-1].status[0].message)
