# amr_sweeper_intent_fusion

Fuses operator speech, human pose/gesture context, and robot state into a
single HRI intent stream. This package deliberately publishes recommendations
only; it does not call mission-executor services and does not publish MQTT.

## Inputs

- `hri/speech_command` (`std_msgs/String`): plain text such as `go there` or a
  JSON object containing `text`, `intent`, `target`, and `confidence`.
- `object_detection/detections` (`amr_sweeper_perception_msgs/DetectionArray`):
  person detections with COCO-style keypoints.
- `localization/odometry_fused` (`nav_msgs/Odometry`): current robot pose.
- `fsm/supervisor_node/fsm_status` (`amr_sweeper_fsm/FSMStatus`): current robot
  execution state and profile.

## Outputs

- `hri/intent` (`std_msgs/String`): normalized fused intent JSON.
- `hri/vda5050_action_suggestion` (`std_msgs/String`): VDA5050-style
  `instantActions` candidate JSON for later review/bridge integration.

## Fusion Policy

- Stop gestures or stop speech win over every other command.
- Speech commands such as `pause`, `resume`, and `navigate` become actionable
  candidates when the robot state is fresh.
- Gesture-only pointing produces `target_reference`, not `navigate`, unless a
  future reviewed flow explicitly allows gesture-only navigation.
- `require_speech_for_navigation` defaults to `true` to keep the first ARISE
  integration conservative.

## Launch

```bash
ros2 launch amr_sweeper_intent_fusion amr_sweeper_intent_fusion.launch.py
```

The maintained defaults live in `config/amr_sweeper_intent_fusion.yaml`.
