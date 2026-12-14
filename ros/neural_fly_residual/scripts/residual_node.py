#!/usr/bin/env python3
"""Publish the Neural-Fly residual acceleration and input health on ROS 1."""

from math import isfinite
from threading import Lock
from time import monotonic_ns

import rospy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import Vector3Stamped
from mavros_msgs.msg import RCOut
from nav_msgs.msg import Odometry

from neural_fly_residual.model import ResidualModel
from neural_fly_residual.stream import ResidualStream


class ResidualNode:
    def __init__(self):
        self.lock = Lock()
        model_path = rospy.get_param("~model_path")
        model = ResidualModel(model_path)
        self.world_frame = rospy.get_param("~world_frame", "uav1/map").lstrip("/")
        self.body_frame = rospy.get_param("~body_frame", "uav1/base_link").lstrip("/")
        publish_hz = float(rospy.get_param("~publish_hz", 30.0))
        reject_out_of_range = rospy.get_param("~reject_out_of_range", True)
        if not isfinite(publish_hz) or publish_hz <= 0:
            raise ValueError("Publish rate must be finite and positive")
        if not isinstance(reject_out_of_range, bool):
            raise ValueError("reject_out_of_range must be a ROS boolean parameter")
        self.stream = ResidualStream(model,
                                     float(rospy.get_param("~max_odom_age_s", 0.10)),
                                     float(rospy.get_param("~max_rc_age_s", 0.10)), reject_out_of_range)
        self.residual_pub = rospy.Publisher("residual_accel", Vector3Stamped, queue_size=1)
        self.status_pub = rospy.Publisher("status", DiagnosticArray, queue_size=1)
        self.last_status = None
        self.last_status_ns = None
        self.odom_sub = rospy.Subscriber("odom", Odometry, self.receive_odometry, queue_size=1, tcp_nodelay=True)
        self.rc_sub = rospy.Subscriber("rc_out", RCOut, self.receive_rc_out, queue_size=1, tcp_nodelay=True)
        self.timer = rospy.Timer(rospy.Duration.from_sec(1.0 / publish_hz), self.publish, reset=True)
        rospy.loginfo("Neural-Fly shadow publisher loaded %s (%s calibration)",
                      model_path, model.metadata["calibration_arm_profile"])

    def receive_odometry(self, message):
        linear = message.twist.twist.linear
        orientation = message.pose.pose.orientation
        with self.lock:
            self.stream.add_odometry(monotonic_ns(), (linear.x, linear.y, linear.z),
                                     (orientation.x, orientation.y, orientation.z, orientation.w))

    def receive_rc_out(self, message):
        with self.lock:
            self.stream.add_rc_output(monotonic_ns(), message.channels)

    def publish(self, _event):
        with self.lock:
            receipt_now_ns = monotonic_ns()
            now = rospy.Time.now()
            estimate = self.stream.estimate(receipt_now_ns)
        if estimate.residual is not None:
            message = Vector3Stamped()
            message.header.stamp = now
            message.header.frame_id = self.world_frame
            message.vector.x, message.vector.y, message.vector.z = map(float, estimate.residual)
            self.residual_pub.publish(message)
        self.publish_status(now, receipt_now_ns, estimate)

    def publish_status(self, now, receipt_now_ns, estimate):
        status_key = (estimate.reason, estimate.outside)
        if (self.last_status_ns is not None and status_key == self.last_status
                and receipt_now_ns - self.last_status_ns < 1_000_000_000):
            return
        status = DiagnosticStatus()
        status.name = rospy.get_name()
        status.hardware_id = self.body_frame
        status.level = DiagnosticStatus.OK if estimate.residual is not None and not estimate.outside else DiagnosticStatus.WARN
        status.message = estimate.reason
        if estimate.odom_age is not None:
            status.values.append(KeyValue("odom_age_s", f"{estimate.odom_age:.4f}"))
        if estimate.rc_age is not None:
            status.values.append(KeyValue("rc_out_age_s", f"{estimate.rc_age:.4f}"))
        if estimate.outside:
            status.values.append(KeyValue("out_of_range_features", ", ".join(estimate.outside)))
        message = DiagnosticArray()
        message.header.stamp = now
        message.status = [status]
        self.status_pub.publish(message)
        self.last_status = status_key
        self.last_status_ns = receipt_now_ns


def main():
    rospy.init_node("neural_fly_residual")
    node = ResidualNode()
    rospy.spin()


if __name__ == "__main__":
    main()
