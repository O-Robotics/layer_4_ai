#!/usr/bin/env python3

import sys
from typing import Optional

import cv2
import numpy as np
import rclpy
from rclpy.exceptions import ParameterUninitializedException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import (
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from sensor_msgs.msg import CompressedImage, Image

try:
    from ultralytics import YOLO, YOLOWorld
except ImportError:
    YOLO = None
    YOLOWorld = None

try:
    from amr_sweeper_perception_msgs.msg import Detection, DetectionArray, KeyPoint2D
    from amr_sweeper_perception_msgs.srv import SetClasses
except ImportError:
    Detection = None
    DetectionArray = None
    KeyPoint2D = None
    SetClasses = None


def _normalize_label(label: str) -> str:
    return str(label).strip()


def _safe_bool(value) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _get_string_array_parameter(node: Node, name: str) -> list[str]:
    try:
        parameter = node.get_parameter(name)
    except ParameterUninitializedException:
        return []

    return list(parameter.get_parameter_value().string_array_value)


def resolve_half_precision(requested_half: bool, device: str) -> bool:
    """Enable FP16 only on CUDA devices so CPU inference never fails or wastes casts."""
    return bool(requested_half) and str(device).strip().lower().startswith("cuda")


def validate_queue_depth(depth: int) -> int:
    """Validate bounded image subscription depth (>= 1)."""
    if int(depth) < 1:
        raise ValueError(f"image_queue_depth must be >= 1, got {depth}")
    return int(depth)


def has_debug_subscribers(pubs) -> bool:
    """Return True if any non-None publisher has inter- or intra-process subscribers."""
    for pub in pubs:
        if pub is None:
            continue
        if pub.get_subscription_count() > 0 or pub.get_intra_process_subscription_count() > 0:
            return True
    return False


def convert_color_if_needed(
    image: np.ndarray, source_encoding: str, target_encoding: str
) -> np.ndarray:
    """Convert image encoding only when source differs from target."""
    source = source_encoding.lower()
    target = target_encoding.lower()
    if source == target:
        return image
    if source == "mono8" and target in {"rgb8", "bgr8"}:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB if target == "rgb8" else cv2.COLOR_GRAY2BGR)
    code_map = {
        ("bgr8", "rgb8"): cv2.COLOR_BGR2RGB,
        ("rgb8", "bgr8"): cv2.COLOR_RGB2BGR,
        ("bgra8", "bgr8"): cv2.COLOR_BGRA2BGR,
        ("bgra8", "rgb8"): cv2.COLOR_BGRA2RGB,
        ("rgba8", "rgb8"): cv2.COLOR_RGBA2RGB,
        ("rgba8", "bgr8"): cv2.COLOR_RGBA2BGR,
    }
    code = code_map.get((source, target))
    return image if code is None else cv2.cvtColor(image, code)


class YoloBackendNode(Node):
    def __init__(self) -> None:
        super().__init__("yolo_backend_node")

        self.declare_parameter("model_type", "World")
        self.declare_parameter("model", "yolov8s-world.pt")
        self.declare_parameter("device", "cuda:0")
        self.declare_parameter("threshold", 0.35)
        self.declare_parameter("iou", 0.7)
        self.declare_parameter("input_image_topic", "/amr_sweeper/depth_camera/color/image_raw")
        self.declare_parameter("input_depth_topic", "")
        self.declare_parameter("input_depth_info_topic", "")
        self.declare_parameter("image_reliability", 2)
        self.declare_parameter("depth_image_reliability", 2)
        self.declare_parameter("depth_info_reliability", 2)
        self.declare_parameter("yolo_encoding", "rgb8")
        self.declare_parameter("enable", True)
        self.declare_parameter("use_tracking", False)
        self.declare_parameter("use_3d", False)
        self.declare_parameter("use_debug", True)
        self.declare_parameter("gate_debug_on_subscribers", True)
        # Depth 1 drops stale queued frames under load so detections stay fresh.
        self.declare_parameter("image_queue_depth", 1)
        self.declare_parameter("fuse_model", False)
        self.declare_parameter("half", False)
        self.declare_parameter("augment", False)
        self.declare_parameter("agnostic_nms", False)
        self.declare_parameter("retina_masks", False)
        self.declare_parameter("max_det", 300)
        self.declare_parameter("imgsz_height", 480)
        self.declare_parameter("imgsz_width", 640)
        self.declare_parameter("output_detections_topic", "detections")
        self.declare_parameter("output_debug_image_topic", "dbg_image")
        self.declare_parameter("output_debug_image_legacy_topic", "debug_image")
        self.declare_parameter("world_class_prompts", Parameter.Type.STRING_ARRAY)

        self.model_type = self.get_parameter("model_type").get_parameter_value().string_value
        self.model_path = self.get_parameter("model").get_parameter_value().string_value
        self.device = self.get_parameter("device").get_parameter_value().string_value
        self.threshold = self.get_parameter("threshold").get_parameter_value().double_value
        self.iou = self.get_parameter("iou").get_parameter_value().double_value
        self.input_image_topic = (
            self.get_parameter("input_image_topic").get_parameter_value().string_value
        )
        self.image_reliability = (
            self.get_parameter("image_reliability").get_parameter_value().integer_value
        )
        self.yolo_encoding = (
            self.get_parameter("yolo_encoding").get_parameter_value().string_value.lower()
        )
        self.enable = self.get_parameter("enable").get_parameter_value().bool_value
        self.use_tracking = self.get_parameter("use_tracking").get_parameter_value().bool_value
        self.use_3d = self.get_parameter("use_3d").get_parameter_value().bool_value
        self.use_debug = self.get_parameter("use_debug").get_parameter_value().bool_value
        self.gate_debug_on_subscribers = (
            self.get_parameter("gate_debug_on_subscribers").get_parameter_value().bool_value
        )
        self.image_queue_depth = validate_queue_depth(
            self.get_parameter("image_queue_depth").get_parameter_value().integer_value
        )
        self.fuse_model = self.get_parameter("fuse_model").get_parameter_value().bool_value
        self.half = self.get_parameter("half").get_parameter_value().bool_value
        self.effective_half = resolve_half_precision(self.half, self.device)
        self.augment = self.get_parameter("augment").get_parameter_value().bool_value
        self.agnostic_nms = (
            self.get_parameter("agnostic_nms").get_parameter_value().bool_value
        )
        self.retina_masks = (
            self.get_parameter("retina_masks").get_parameter_value().bool_value
        )
        self.max_det = self.get_parameter("max_det").get_parameter_value().integer_value
        self.imgsz_height = (
            self.get_parameter("imgsz_height").get_parameter_value().integer_value
        )
        self.imgsz_width = self.get_parameter("imgsz_width").get_parameter_value().integer_value
        self.output_detections_topic = (
            self.get_parameter("output_detections_topic").get_parameter_value().string_value
        )
        self.output_debug_image_topic = (
            self.get_parameter("output_debug_image_topic").get_parameter_value().string_value
        )
        self.output_debug_image_legacy_topic = (
            self.get_parameter("output_debug_image_legacy_topic")
            .get_parameter_value()
            .string_value
        )
        self.world_class_prompts = _get_string_array_parameter(
            self, "world_class_prompts"
        )

        if YOLO is None or DetectionArray is None or Detection is None or KeyPoint2D is None:
            raise RuntimeError(
                "amr_sweeper_yolo_backend requires ultralytics and amr_sweeper_perception_msgs in the sourced workspace."
            )

        self._model = self._load_model()
        self._input_is_compressed = self.input_image_topic.rstrip("/").endswith("/compressed")

        qos = self._build_qos_profile(self.image_reliability)
        if self._input_is_compressed:
            self.image_sub = self.create_subscription(
                CompressedImage,
                self.input_image_topic,
                self._compressed_image_callback,
                qos,
            )
        else:
            self.image_sub = self.create_subscription(
                Image,
                self.input_image_topic,
                self._image_callback,
                qos,
            )

        self.detections_pub = self.create_publisher(
            DetectionArray, self.output_detections_topic, 10
        )
        self.debug_image_pub = self.create_publisher(
            Image, self.output_debug_image_topic, 10
        )
        self.debug_image_legacy_pub = None
        if (
            self.output_debug_image_legacy_topic
            and self.output_debug_image_legacy_topic != self.output_debug_image_topic
        ):
            self.debug_image_legacy_pub = self.create_publisher(
                Image, self.output_debug_image_legacy_topic, 10
            )

        self.set_classes_srv = None
        if SetClasses is not None and self._is_world_model():
            self.set_classes_srv = self.create_service(
                SetClasses,
                "set_classes",
                self._set_classes_callback,
            )

        self.get_logger().info(
            "Loaded %s model '%s' on %s; input=%s; compressed=%s; tracking=%s; 3d=%s"
            % (
                self.model_type,
                self.model_path,
                self.device,
                self.input_image_topic,
                self._input_is_compressed,
                self.use_tracking,
                self.use_3d,
            )
        )
        if self.use_tracking:
            self.get_logger().warn("Tracking is accepted for compatibility but not implemented yet.")
        if self.use_3d:
            self.get_logger().warn("3D detections are accepted for compatibility but not implemented yet.")

    def _build_qos_profile(self, reliability: int) -> QoSProfile:
        reliability_policy = (
            ReliabilityPolicy.BEST_EFFORT if reliability == 2 else ReliabilityPolicy.RELIABLE
        )
        return QoSProfile(
            reliability=reliability_policy,
            history=HistoryPolicy.KEEP_LAST,
            depth=self.image_queue_depth,
        )

    def _is_world_model(self) -> bool:
        return self.model_type.strip().lower() == "world"

    def _is_exported_model(self) -> bool:
        lowered = self.model_path.strip().lower()
        return lowered.endswith((".onnx", ".engine", ".trt"))

    def _load_model(self):
        if self._is_world_model():
            if YOLOWorld is None:
                raise RuntimeError("YOLOWorld is not available in the installed ultralytics package.")
            model = YOLOWorld(self.model_path)
            if self.world_class_prompts and hasattr(model, "set_classes"):
                model.set_classes(self.world_class_prompts)
        else:
            model = YOLO(self.model_path)

        if hasattr(model, "to") and not self._is_exported_model():
            model.to(self.device)
        if self.fuse_model and hasattr(model, "fuse") and not self._is_exported_model():
            try:
                model.fuse()
            except Exception as error:  # pragma: no cover - backend-specific behavior
                self.get_logger().warn(f"Could not fuse model: {error}")
        return model

    def _set_classes_callback(self, request, response):
        if not self._is_world_model() or not hasattr(self._model, "set_classes"):
            self.get_logger().warn("Ignoring set_classes request because current model is not YOLO-World.")
            response.success = False
            response.message = "current model is not YOLO-World"
            return response

        classes = [_normalize_label(value) for value in list(request.classes) if value.strip()]
        if not classes:
            self.get_logger().warn("Received empty class list; keeping current YOLO-World classes.")
            response.success = False
            response.message = "empty class list"
            return response

        self.world_class_prompts = classes
        self._model.set_classes(self.world_class_prompts)
        self.get_logger().info("Updated YOLO-World classes to: %s" % ", ".join(self.world_class_prompts))
        response.success = True
        response.message = "classes updated"
        return response

    def _compressed_image_callback(self, msg: CompressedImage) -> None:
        if not self.enable:
            return

        np_buffer = np.frombuffer(msg.data, dtype=np.uint8)
        decoded = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
        if decoded is None:
            self.get_logger().error("Could not decode compressed input image.")
            return

        image = self._convert_color(decoded, "bgr8", self.yolo_encoding)
        self._run_inference(image, msg.header)

    def _image_callback(self, msg: Image) -> None:
        if not self.enable:
            return

        image = self._ros_image_to_numpy(msg)
        if image is None:
            return

        image = self._convert_color(image, msg.encoding.lower(), self.yolo_encoding)
        self._run_inference(image, msg.header)

    def _ros_image_to_numpy(self, msg: Image) -> Optional[np.ndarray]:
        encoding = msg.encoding.lower()
        if encoding not in {"rgb8", "bgr8", "mono8", "rgba8", "bgra8"}:
            self.get_logger().error("Unsupported image encoding '%s' on %s" % (msg.encoding, self.input_image_topic))
            return None

        channels = {"mono8": 1, "rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}[encoding]
        flat = np.frombuffer(msg.data, dtype=np.uint8)

        if channels == 1:
            try:
                image = flat.reshape((msg.height, msg.step))[:, : msg.width]
            except ValueError:
                self.get_logger().error("Could not reshape mono image from %s" % self.input_image_topic)
                return None
            return image

        try:
            image = flat.reshape((msg.height, msg.step // channels, channels))[:, : msg.width, :]
        except ValueError:
            self.get_logger().error("Could not reshape color image from %s" % self.input_image_topic)
            return None
        return image

    def _convert_color(
        self, image: np.ndarray, source_encoding: str, target_encoding: str
    ) -> np.ndarray:
        return convert_color_if_needed(image, source_encoding, target_encoding)

    def _run_inference(self, image: np.ndarray, header) -> None:
        predict_kwargs = {
            "source": image,
            "verbose": False,
            "conf": float(self.threshold),
            "iou": float(self.iou),
            "device": self.device,
            "half": bool(self.effective_half),
            "augment": bool(self.augment),
            "agnostic_nms": bool(self.agnostic_nms),
            "retina_masks": bool(self.retina_masks),
            "max_det": int(self.max_det),
        }
        if self.imgsz_height > 0 and self.imgsz_width > 0:
            predict_kwargs["imgsz"] = (int(self.imgsz_height), int(self.imgsz_width))

        results = self._model.predict(**predict_kwargs)
        if not results:
            empty = DetectionArray()
            empty.header = header
            self.detections_pub.publish(empty)
            return

        result = results[0]
        detections_msg = DetectionArray()
        detections_msg.header = header
        detections_msg.detections = self._result_to_detections(result)
        self.detections_pub.publish(detections_msg)

        if self.use_debug and (
            not self.gate_debug_on_subscribers or
            has_debug_subscribers((self.debug_image_pub, self.debug_image_legacy_pub))
        ):
            debug_image = result.plot()
            debug_msg = self._numpy_to_image_msg(debug_image, header, "bgr8")
            self.debug_image_pub.publish(debug_msg)
            if self.debug_image_legacy_pub is not None:
                self.debug_image_legacy_pub.publish(debug_msg)

    def _result_to_detections(self, result) -> list:
        detections = []
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return detections

        names = getattr(result, "names", {}) or {}
        keypoints = getattr(result, "keypoints", None)
        keypoint_xy = getattr(keypoints, "xy", None) if keypoints is not None else None
        keypoint_conf = getattr(keypoints, "conf", None) if keypoints is not None else None

        for index in range(len(boxes)):
            box = boxes[index]
            detection = Detection()

            class_id = int(box.cls.item()) if getattr(box, "cls", None) is not None else -1
            detection.class_id = class_id
            detection.class_name = str(names.get(class_id, class_id))
            detection.score = float(box.conf.item()) if getattr(box, "conf", None) is not None else 0.0

            xyxy = box.xyxy[0].tolist()
            x1, y1, x2, y2 = [float(value) for value in xyxy]
            width = max(0.0, x2 - x1)
            height = max(0.0, y2 - y1)
            detection.bbox.center.position.x = x1 + (width / 2.0)
            detection.bbox.center.position.y = y1 + (height / 2.0)
            detection.bbox.center.theta = 0.0
            detection.bbox.size.x = width
            detection.bbox.size.y = height

            if keypoint_xy is not None and index < len(keypoint_xy):
                points_xy = keypoint_xy[index]
                points_conf = keypoint_conf[index] if keypoint_conf is not None else None
                for point_index in range(len(points_xy)):
                    keypoint = KeyPoint2D()
                    keypoint.id = point_index
                    keypoint.point.x = float(points_xy[point_index][0].item())
                    keypoint.point.y = float(points_xy[point_index][1].item())
                    if points_conf is not None:
                        keypoint.score = float(points_conf[point_index].item())
                    else:
                        keypoint.score = 0.0
                    detection.keypoints.data.append(keypoint)

            detections.append(detection)

        return detections

    def _numpy_to_image_msg(self, image: np.ndarray, header, encoding: str) -> Image:
        msg = Image()
        msg.header = header
        msg.height = int(image.shape[0])
        msg.width = int(image.shape[1])
        msg.encoding = encoding
        msg.is_bigendian = 0
        channels = 1 if image.ndim == 2 else image.shape[2]
        msg.step = int(msg.width * channels)
        msg.data = image.tobytes()
        return msg


def main() -> int:
    if YOLO is None or DetectionArray is None:
        print(
            "amr_sweeper_yolo_backend requires ultralytics and amr_sweeper_perception_msgs to be installed.",
            file=sys.stderr,
        )
        return 1

    rclpy.init()
    try:
        node = YoloBackendNode()
    except Exception as error:  # pragma: no cover - startup diagnostics
        print(f"Failed to start yolo backend: {error}", file=sys.stderr)
        rclpy.shutdown()
        return 1

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
