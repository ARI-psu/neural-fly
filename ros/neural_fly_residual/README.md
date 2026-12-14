# AM960 Neural-Fly residual publisher

`neural_fly_residual` is a ROS 1 Catkin package. It runs NumPy inference at 30 Hz using the latest odometry and motor PWM callbacks and publishes residual acceleration for logging or control.

## ROS interface

- `/uav1/odometry` is `nav_msgs/Odometry`. The node treats `twist.twist.linear` as body FLU velocity and rotates it into world ENU using the odometry orientation. Input frame names may vary by device.
- `/uav1/mavros/rc/out` is `mavros_msgs/RCOut`. The node uses the first six channels in log order and divides the PWM values in microseconds by 1,000. It normalizes the `xyzw` quaternion and chooses the hemisphere with `q_w <= 0`.
- `/uav1/neural_fly/residual_accel` is `geometry_msgs/Vector3Stamped`. The default frame is `uav1/map`. The timestamp is the inference time and the values are in m/s². The model target is measured net acceleration minus nominal net acceleration.
- `/uav1/neural_fly/status` is `diagnostic_msgs/DiagnosticArray`. It reports invalid, stale, and out-of-range inputs. Input age uses the local monotonic clock and defaults to a 100 ms limit for each topic. Missing, invalid, or stale inputs suspend residual publication. So do inputs outside the calibration range by default. `reject_out_of_range:=false` allows extrapolation and still reports `WARN`.

The bundled model was trained on 3 Hz low-pass residual labels with four arm-motion domains (fixed, slow, medium, and fast). Export fits a single linear head `A` using 19 fixed-arm training trajectories and applies the training coefficient norm limit of 10. The deployed head stays fixed at runtime.

## Build and launch

Place this package in the AM960 Catkin workspace's `src` directory, then build the workspace. Start the flight stack and the residual node on the same ROS master. The node pairs the latest callbacks using local receipt times, so source devices can use independent clocks.

```bash
catkin_make
source devel/setup.bash
roslaunch neural_fly_residual residual.launch
```

```bash
rostopic info /uav1/odometry
rostopic info /uav1/mavros/rc/out
rostopic hz /uav1/neural_fly/residual_accel
rostopic echo /uav1/neural_fly/status
```

In the `traj039` bag, `RCOut` ran at about 20 Hz, so some inference cycles reuse the latest PWM sample. The `robot_namespace` launch argument defaults to `uav1` and takes a name without a leading slash. Use `model_path`, `odom_topic`, and `rc_out_topic` to override the defaults. `world_frame` sets the residual message's frame label and `body_frame` sets the diagnostic hardware ID. For simulated time, replay the bag with `/clock` and set `/use_sim_time` for ROS timers and output timestamps.

An existing `am_mpc` launch file can include the publisher.

```xml
<include file="$(find neural_fly_residual)/launch/residual.launch"/>
```

## Controller integration

With Rate MPC, apply the compensation in world coordinates as `a_cmd_W = a_MPC_W - alpha * a_res_W` before the existing body thrust conversion and limits.

The `traj039` bag recorded `/uav1/wrench_controller` publishing `mav_msgs/RateThrust` to `/uav1/pid/rate_thrust_command`. `/uav1/core_behavior_executive` forwarded that message to `/uav1/rate_thrust_command`. `/uav1/control_command_guard` published the final `/uav1/mavros/setpoint_raw/rate_throttle` command. The recorded `RateThrust.thrust` was normalized body-frame thrust and matched the final MAVROS throttle vector.

For PID control, insert a compensator between the wrench controller and the executive. Remap `/uav1/pid/rate_thrust_command` to `/uav1/pid/rate_thrust_nominal` within the wrench controller node's scope. The compensator subscribes to the nominal command, residual, and odometry orientation and republishes `mav_msgs/RateThrust` on `/uav1/pid/rate_thrust_command`.

Use the same hover-thrust calibration `h` as the wrench controller and keep the existing thrust limits.

```text
delta_thrust_B = -alpha * (h / 9.81) * R_WB.T @ residual_accel_W
thrust_out_B   = apply_existing_limits(thrust_nominal_B + delta_thrust_B)
```

Preserve `header` and `angular_rates` and pass through the original command if the residual is stale, its frame is unsuitable for the consumer, or compensation is disabled. Use `alpha=0` to verify pass-through. In `external_rate` mode, apply compensation on the MPC publishing path. The package provides the residual publisher for either integration.

```bash
rosnode info /uav1/wrench_controller
rostopic info /uav1/pid/rate_thrust_command
rostopic info /uav1/mavros/setpoint_raw/rate_throttle
rosparam get /uav1/wrench_controller/inner_loop_mode
```

## Offline training and export

Run the examples from the repository root. Offline tools use Python 3.11 with NumPy, PyTorch, SciPy, pandas, and Matplotlib. Place the AM960 trajectory CSVs and their manifest in `data/am960-nowind/`. The offline exporter requires the original manifest when regenerating an existing model. The ROS node loads `models/am960_fixed_3hz.npz` directly and runs with NumPy in the ROS Python environment.

To generate a dataset from the sibling `am_residual_learning` project, use an environment with `rosbags`.

```bash
python am960_data.py --export-from ../../am_residual_learning --data data/am960-nowind
```

Use the bundled PyTorch checkpoint to regenerate the deployment artifact. Export verifies the NumPy prediction against PyTorch on the calibration inputs.

```bash
python ros/neural_fly_residual/tools/train_export.py \
  --output /tmp/am960_fixed_3hz.npz
```

Retrain the four-domain representation, select the upstream notebook's epoch 200 checkpoint from the 1,000-epoch run, and export to a separate file.

```bash
python ros/neural_fly_residual/tools/train_export.py --train \
  --run outputs/am960-nf-deployment-run \
  --output /tmp/am960_nf_deployment.npz
```

Use `--run` without `--train` to export an existing run and set `model_path` in the ROS launch to load an exported `.npz`. The file includes source hashes, calibration trajectory IDs, input bounds, weights, and the fitted linear head.

## Tests

Run the inference and publisher unit tests without a ROS installation.

```bash
PYTHONPATH=ros/neural_fly_residual/src \
  python -m unittest discover -s ros/neural_fly_residual/test
```
