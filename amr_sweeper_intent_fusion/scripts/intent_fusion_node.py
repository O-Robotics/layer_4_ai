#!/usr/bin/env python3

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import re
from typing import Any
from uuid import uuid4

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String

try:
    from amr_sweeper_fsm.msg import FSMStatus
except ImportError:  # pragma: no cover - allows syntax checks outside ROS workspace.
    FSMStatus = None

try:
    from amr_sweeper_perception_msgs.msg import DetectionArray
except ImportError:  # pragma: no cover - allows syntax checks outside ROS workspace.
    DetectionArray = None


COCO_LEFT_SHOULDER = 5
COCO_RIGHT_SHOULDER = 6
COCO_LEFT_ELBOW = 7
COCO_RIGHT_ELBOW = 8
COCO_LEFT_WRIST = 9
COCO_RIGHT_WRIST = 10


@dataclass
class SpeechContext:
    text: str = ""
    intent: str = "none"
    target_label: str = ""
    confidence: float = 0.0
    stamp_sec: float | None = None


@dataclass
class GestureContext:
    label: str = "none"
    confidence: float = 0.0
    human_present: bool = False
    frame_id: str = ""
    stamp_sec: float | None = None


@dataclass
class RobotContext:
    fsm_state: str = "unknown"
    fsm_profile: int = 0
    x: float | None = None
    y: float | None = None
    yaw: float | None = None
    linear_speed: float | None = None
    odom_stamp_sec: float | None = None


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _stamp_to_sec(stamp: Any) -> float | None:
    try:
        return float(stamp.sec) + float(stamp.nanosec) / 1_000_000_000.0
    except AttributeError:
        return None


def _now_sec(node: Node) -> float:
    return float(node.get_clock().now().nanoseconds) / 1_000_000_000.0


def _yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def _json_or_text(raw_text: str) -> tuple[dict[str, Any] | None, str]:
    text = raw_text.strip()
    if not text:
        return None, ""
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None, text
    if isinstance(parsed, dict):
        return parsed, str(parsed.get("text", parsed.get("transcript", ""))).strip()
    return None, text


def _extract_target_label(text: str) -> str:
    lowered = text.lower()
    for pattern in (
        r"\b(?:go|move|navigate|drive|head)\s+(?:to|towards|toward)\s+(?P<target>.+)$",
        r"\b(?:take|bring)\s+(?:me|us|the robot)?\s*(?:to|towards|toward)\s+(?P<target>.+)$",
    ):
        match = re.search(pattern, lowered)
        if match:
            target = match.group("target")
            target = re.split(r"\b(?:please|now|thanks|thank you)\b", target)[0]
            return target.strip(" .,!?:;")
    return ""


def _classify_speech(raw_text: str, now_sec: float) -> SpeechContext:
    parsed, text = _json_or_text(raw_text)
    if parsed is not None:
        explicit_intent = str(parsed.get("intent", "")).strip().lower()
        target = parsed.get("target", "")
        if isinstance(target, dict):
            target_label = str(target.get("label", target.get("name", ""))).strip()
        else:
            target_label = str(target).strip()
        return SpeechContext(
            text=text,
            intent=explicit_intent or _classify_speech_intent(text),
            target_label=target_label or _extract_target_label(text),
            confidence=float(parsed.get("confidence", 0.9) or 0.9),
            stamp_sec=now_sec,
        )

    return SpeechContext(
        text=text,
        intent=_classify_speech_intent(text),
        target_label=_extract_target_label(text),
        confidence=0.8 if text else 0.0,
        stamp_sec=now_sec,
    )


def _classify_speech_intent(text: str) -> str:
    lowered = text.lower().strip()
    if not lowered:
        return "none"
    if re.search(r"\b(stop|halt|freeze|emergency stop)\b", lowered):
        return "stop"
    if re.search(r"\b(pause|wait|hold)\b", lowered):
        return "pause"
    if re.search(r"\b(resume|continue|carry on)\b", lowered):
        return "resume"
    if re.search(r"\b(go|move|navigate|drive|head|take|bring|come)\b", lowered):
        return "navigate"
    return "inform"


def _keypoint_map(detection: Any) -> dict[int, Any]:
    points: dict[int, Any] = {}
    for point in getattr(getattr(detection, "keypoints", None), "data", []):
        points[int(point.id)] = point
    return points


def _point_ok(points: dict[int, Any], point_id: int, min_score: float) -> Any | None:
    point = points.get(point_id)
    if point is None or float(point.score) < min_score:
        return None
    return point


def _classify_stop_signal(points: dict[int, Any], min_score: float) -> float | None:
    left_shoulder = _point_ok(points, COCO_LEFT_SHOULDER, min_score)
    right_shoulder = _point_ok(points, COCO_RIGHT_SHOULDER, min_score)
    left_elbow = _point_ok(points, COCO_LEFT_ELBOW, min_score)
    right_elbow = _point_ok(points, COCO_RIGHT_ELBOW, min_score)
    left_wrist = _point_ok(points, COCO_LEFT_WRIST, min_score)
    right_wrist = _point_ok(points, COCO_RIGHT_WRIST, min_score)
    if not all((left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist)):
        return None

    shoulder_span = abs(right_shoulder.point.x - left_shoulder.point.x)
    if shoulder_span < 1.0:
        return None
    wrist_y_tolerance = max(20.0, shoulder_span * 0.6)
    elbow_drop_margin = max(8.0, shoulder_span * 0.12)
    wrists_near_shoulder_line = (
        abs(left_wrist.point.y - left_shoulder.point.y) <= wrist_y_tolerance
        and abs(right_wrist.point.y - right_shoulder.point.y) <= wrist_y_tolerance
        and abs(left_wrist.point.y - right_wrist.point.y) <= wrist_y_tolerance
    )
    elbows_below_wrists = (
        left_elbow.point.y >= left_wrist.point.y + elbow_drop_margin
        and right_elbow.point.y >= right_wrist.point.y + elbow_drop_margin
    )
    wrists_spread = (right_wrist.point.x - left_wrist.point.x) >= shoulder_span * 0.7
    if wrists_near_shoulder_line and elbows_below_wrists and wrists_spread:
        return min(
            float(left_shoulder.score),
            float(right_shoulder.score),
            float(left_elbow.score),
            float(right_elbow.score),
            float(left_wrist.score),
            float(right_wrist.score),
        )
    return None


def _classify_gesture_from_detection_array(
    msg: Any,
    min_person_score: float,
    min_keypoint_score: float,
) -> GestureContext:
    best_detection = None
    best_score = -1.0
    for detection in getattr(msg, "detections", []):
        if str(detection.class_name).strip().lower() != "person":
            continue
        score = float(detection.score)
        if score >= min_person_score and score > best_score:
            best_detection = detection
            best_score = score

    stamp_sec = _stamp_to_sec(msg.header.stamp)
    if best_detection is None:
        return GestureContext(
            label="none",
            confidence=0.0,
            human_present=False,
            frame_id=str(getattr(msg.header, "frame_id", "")),
            stamp_sec=stamp_sec,
        )

    points = _keypoint_map(best_detection)
    stop_confidence = _classify_stop_signal(points, min_keypoint_score)
    if stop_confidence is not None:
        return GestureContext("stop_signal", stop_confidence, True, msg.header.frame_id, stamp_sec)

    left_shoulder = _point_ok(points, COCO_LEFT_SHOULDER, min_keypoint_score)
    right_shoulder = _point_ok(points, COCO_RIGHT_SHOULDER, min_keypoint_score)
    left_elbow = _point_ok(points, COCO_LEFT_ELBOW, min_keypoint_score)
    right_elbow = _point_ok(points, COCO_RIGHT_ELBOW, min_keypoint_score)
    left_wrist = _point_ok(points, COCO_LEFT_WRIST, min_keypoint_score)
    right_wrist = _point_ok(points, COCO_RIGHT_WRIST, min_keypoint_score)

    if right_shoulder and right_elbow and right_wrist:
        if (
            abs(right_wrist.point.y - right_shoulder.point.y) < 30.0
            and right_wrist.point.x > right_elbow.point.x > right_shoulder.point.x
        ):
            confidence = min(float(right_shoulder.score), float(right_elbow.score), float(right_wrist.score))
            return GestureContext("point_right", confidence, True, msg.header.frame_id, stamp_sec)

    if left_shoulder and left_elbow and left_wrist:
        if (
            abs(left_wrist.point.y - left_shoulder.point.y) < 30.0
            and left_wrist.point.x < left_elbow.point.x < left_shoulder.point.x
        ):
            confidence = min(float(left_shoulder.score), float(left_elbow.score), float(left_wrist.score))
            return GestureContext("point_left", confidence, True, msg.header.frame_id, stamp_sec)

    left_hand_up = bool(left_wrist and left_shoulder and left_wrist.point.y < left_shoulder.point.y)
    right_hand_up = bool(right_wrist and right_shoulder and right_wrist.point.y < right_shoulder.point.y)
    if left_hand_up and right_hand_up:
        return GestureContext("both_hands_up", min(float(left_wrist.score), float(right_wrist.score)), True, msg.header.frame_id, stamp_sec)
    if left_hand_up:
        return GestureContext("left_hand_up", float(left_wrist.score), True, msg.header.frame_id, stamp_sec)
    if right_hand_up:
        return GestureContext("right_hand_up", float(right_wrist.score), True, msg.header.frame_id, stamp_sec)
    return GestureContext("person_visible", best_score, True, msg.header.frame_id, stamp_sec)


class IntentFusionNode(Node):
    def __init__(self) -> None:
        super().__init__("intent_fusion_node")

        self.declare_parameter("speech_command_topic", "hri/speech_command")
        self.declare_parameter("detections_topic", "object_detection/detections")
        self.declare_parameter("odometry_topic", "localization/odometry_fused")
        self.declare_parameter("fsm_status_topic", "fsm/supervisor_node/fsm_status")
        self.declare_parameter("intent_topic", "hri/intent")
        self.declare_parameter("vda5050_action_topic", "hri/vda5050_action_suggestion")
        self.declare_parameter("publish_rate_hz", 5.0)
        self.declare_parameter("min_person_score", 0.35)
        self.declare_parameter("min_keypoint_score", 0.35)
        self.declare_parameter("max_speech_age_seconds", 8.0)
        self.declare_parameter("max_gesture_age_seconds", 2.0)
        self.declare_parameter("max_robot_state_age_seconds", 2.0)
        self.declare_parameter("manufacturer", "O-Robotics")
        self.declare_parameter("serial_number", "amr_sweeper")
        self.declare_parameter("vda5050_version", "3.0.0")
        self.declare_parameter("require_speech_for_navigation", True)
        self.declare_parameter("gesture_direction_targets_json", "{}")

        self.min_person_score = self.get_parameter("min_person_score").value
        self.min_keypoint_score = self.get_parameter("min_keypoint_score").value
        self.max_speech_age = self.get_parameter("max_speech_age_seconds").value
        self.max_gesture_age = self.get_parameter("max_gesture_age_seconds").value
        self.max_robot_state_age = self.get_parameter("max_robot_state_age_seconds").value
        self.manufacturer = str(self.get_parameter("manufacturer").value)
        self.serial_number = str(self.get_parameter("serial_number").value)
        self.vda5050_version = str(self.get_parameter("vda5050_version").value)
        self.require_speech_for_navigation = bool(
            self.get_parameter("require_speech_for_navigation").value
        )
        self.gesture_direction_targets = self._load_gesture_direction_targets()

        self.speech = SpeechContext()
        self.gesture = GestureContext()
        self.robot = RobotContext()
        self._header_id = 0

        self.intent_pub = self.create_publisher(String, str(self.get_parameter("intent_topic").value), 10)
        self.action_pub = self.create_publisher(
            String,
            str(self.get_parameter("vda5050_action_topic").value),
            10,
        )

        self.create_subscription(
            String,
            str(self.get_parameter("speech_command_topic").value),
            self._speech_callback,
            10,
        )
        self.create_subscription(
            Odometry,
            str(self.get_parameter("odometry_topic").value),
            self._odometry_callback,
            10,
        )
        if DetectionArray is not None:
            self.create_subscription(
                DetectionArray,
                str(self.get_parameter("detections_topic").value),
                self._detections_callback,
                10,
            )
        else:
            self.get_logger().warn("amr_sweeper_perception_msgs is not available; gesture fusion disabled.")

        if FSMStatus is not None:
            self.create_subscription(
                FSMStatus,
                str(self.get_parameter("fsm_status_topic").value),
                self._fsm_status_callback,
                10,
            )
        else:
            self.get_logger().warn("amr_sweeper_fsm is not available; FSM-state context disabled.")

        publish_rate_hz = max(0.1, float(self.get_parameter("publish_rate_hz").value))
        self.create_timer(1.0 / publish_rate_hz, self._publish_fused_intent)
        self.get_logger().info("Intent fusion node ready; publishing HRI intent recommendations only.")

    def _load_gesture_direction_targets(self) -> dict[str, str]:
        raw = str(self.get_parameter("gesture_direction_targets_json").value or "{}")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            self.get_logger().warn("gesture_direction_targets_json is invalid; ignoring.")
            return {}
        if not isinstance(parsed, dict):
            return {}
        return {str(key): str(value) for key, value in parsed.items()}

    def _speech_callback(self, msg: String) -> None:
        self.speech = _classify_speech(str(msg.data), _now_sec(self))

    def _detections_callback(self, msg: Any) -> None:
        self.gesture = _classify_gesture_from_detection_array(
            msg,
            min_person_score=float(self.min_person_score),
            min_keypoint_score=float(self.min_keypoint_score),
        )

    def _odometry_callback(self, msg: Odometry) -> None:
        pose = msg.pose.pose
        twist = msg.twist.twist
        self.robot.x = float(pose.position.x)
        self.robot.y = float(pose.position.y)
        self.robot.yaw = _yaw_from_quaternion(
            float(pose.orientation.x),
            float(pose.orientation.y),
            float(pose.orientation.z),
            float(pose.orientation.w),
        )
        self.robot.linear_speed = math.hypot(float(twist.linear.x), float(twist.linear.y))
        self.robot.odom_stamp_sec = _stamp_to_sec(msg.header.stamp)

    def _fsm_status_callback(self, msg: Any) -> None:
        self.robot.fsm_state = str(msg.current_state or "unknown")
        self.robot.fsm_profile = int(msg.current_profile)

    def _fresh(self, stamp_sec: float | None, max_age: float, now_sec: float) -> bool:
        if stamp_sec is None:
            return False
        return (now_sec - stamp_sec) <= max_age

    def _publish_fused_intent(self) -> None:
        now_sec = _now_sec(self)
        speech = self.speech if self._fresh(self.speech.stamp_sec, self.max_speech_age, now_sec) else SpeechContext()
        gesture = (
            self.gesture
            if self._fresh(self.gesture.stamp_sec, self.max_gesture_age, now_sec)
            else GestureContext(label="stale" if self.gesture.human_present else "none")
        )
        robot_fresh = self._fresh(self.robot.odom_stamp_sec, self.max_robot_state_age, now_sec)

        intent, target, confidence, status, reason = self._fuse(speech, gesture, robot_fresh)
        intent_payload = self._intent_payload(
            now_sec,
            speech,
            gesture,
            intent,
            target,
            confidence,
            status,
            reason,
            robot_fresh,
        )
        action_payload = self._vda5050_action_payload(intent_payload)

        self.intent_pub.publish(String(data=json.dumps(intent_payload, sort_keys=True)))
        self.action_pub.publish(String(data=json.dumps(action_payload, sort_keys=True)))

    def _fuse(
        self,
        speech: SpeechContext,
        gesture: GestureContext,
        robot_fresh: bool,
    ) -> tuple[str, dict[str, Any], float, str, str]:
        if speech.intent == "stop" or gesture.label == "stop_signal":
            confidence = max(speech.confidence if speech.intent == "stop" else 0.0, gesture.confidence)
            return "stop", {"type": "none"}, _clamp01(confidence), "candidate", "stop signal has priority"

        if speech.intent in {"pause", "resume"}:
            return speech.intent, {"type": "none"}, _clamp01(speech.confidence), "candidate", "speech command"

        target = self._resolve_target(speech, gesture)
        if speech.intent == "navigate":
            confidence = speech.confidence
            if gesture.label.startswith("point_"):
                confidence = min(1.0, confidence + 0.15 * max(0.0, gesture.confidence))
            status = "candidate"
            reason = "speech navigation command"
            if not robot_fresh:
                status = "blocked"
                reason = "robot odometry context is stale or missing"
            elif target.get("type") == "unknown":
                status = "ambiguous"
                reason = "navigation command has no resolved target"
            return "navigate", target, _clamp01(confidence), status, reason

        if gesture.label.startswith("point_"):
            target = self._resolve_target(speech, gesture)
            intent = "target_reference"
            status = "candidate"
            reason = "gesture identified a target reference"
            if self.require_speech_for_navigation:
                reason = "gesture-only target reference; speech required before navigation"
            return intent, target, _clamp01(gesture.confidence), status, reason

        if speech.intent != "none":
            return speech.intent, target, _clamp01(speech.confidence), "ambiguous", "speech intent is not actionable yet"
        return "none", {"type": "unknown"}, 0.0, "idle", "no fresh HRI command"

    def _resolve_target(self, speech: SpeechContext, gesture: GestureContext) -> dict[str, Any]:
        if speech.target_label:
            return {"type": "named_location", "label": speech.target_label, "source": "speech"}

        if gesture.label in {"point_left", "point_right"}:
            direction = "left" if gesture.label == "point_left" else "right"
            mapped_target = self.gesture_direction_targets.get(direction, "")
            if mapped_target:
                return {
                    "type": "named_location",
                    "label": mapped_target,
                    "direction": direction,
                    "source": "gesture_mapping",
                }
            return {
                "type": "relative_direction",
                "direction": direction,
                "source": "gesture",
            }
        return {"type": "unknown"}

    def _intent_payload(
        self,
        now_sec: float,
        speech: SpeechContext,
        gesture: GestureContext,
        intent: str,
        target: dict[str, Any],
        confidence: float,
        status: str,
        reason: str,
        robot_fresh: bool,
    ) -> dict[str, Any]:
        return {
            "stamp": now_sec,
            "intent": intent,
            "confidence": confidence,
            "status": status,
            "reason": reason,
            "target": target,
            "speech": {
                "text": speech.text,
                "intent": speech.intent,
                "target_label": speech.target_label,
                "confidence": speech.confidence,
            },
            "gesture": {
                "label": gesture.label,
                "confidence": gesture.confidence,
                "human_present": gesture.human_present,
                "frame_id": gesture.frame_id,
            },
            "robot": {
                "fresh": robot_fresh,
                "fsm_state": self.robot.fsm_state,
                "fsm_profile": self.robot.fsm_profile,
                "x": self.robot.x,
                "y": self.robot.y,
                "yaw": self.robot.yaw,
                "linear_speed": self.robot.linear_speed,
            },
        }

    def _vda5050_action_payload(self, intent_payload: dict[str, Any]) -> dict[str, Any]:
        self._header_id += 1
        intent = str(intent_payload["intent"])
        target = intent_payload.get("target", {})
        action_type = {
            "stop": "hri_stop",
            "pause": "hri_pause",
            "resume": "hri_resume",
            "navigate": "hri_navigate_to",
            "target_reference": "hri_target_reference",
        }.get(intent, "hri_noop")

        action_parameters = [
            {"key": "intent", "value": intent},
            {"key": "status", "value": str(intent_payload.get("status", ""))},
            {"key": "reason", "value": str(intent_payload.get("reason", ""))},
            {"key": "confidence", "value": f"{float(intent_payload.get('confidence', 0.0)):.3f}"},
            {"key": "target_type", "value": str(target.get("type", "unknown"))},
        ]
        for key in ("label", "direction", "source"):
            if key in target:
                action_parameters.append({"key": f"target_{key}", "value": str(target[key])})

        return {
            "headerId": self._header_id,
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "version": self.vda5050_version,
            "manufacturer": self.manufacturer,
            "serialNumber": self.serial_number,
            "instantActions": [
                {
                    "actionType": action_type,
                    "actionId": f"hri-{uuid4()}",
                    "blockingType": "HARD" if intent in {"stop", "pause", "navigate"} else "NONE",
                    "actionParameters": action_parameters,
                }
            ],
            "hriIntent": intent_payload,
        }


def main(args: list[str] | None = None) -> int:
    rclpy.init(args=args)
    node = IntentFusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
