import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
from cv_bridge import CvBridge
from ultralytics import YOLO
import cv2
import numpy as np
import json
import time

class DetectionNode(Node):
    def __init__(self):
        super().__init__("tech_detection_node")   
    

        self.declare_parameter("model_path", "/home/melike/ros2_ws/src/tech_detection_node/models/bestson.pt")
        self.declare_parameter("confidence_threshold",0.30)
        self.declare_parameter("iou_threshold",0.45)
        self.declare_parameter("device","cpu")   # "cpu" or "cuda:0"
        self.declare_parameter("image_topic","/image/raw")
        self.declare_parameter("detection_topic","/detection/camera")
        self.declare_parameter("publish_annotated_image", True)
        self.declare_parameter("annotated_image_topic", "/detection/annotated_image")
        self.declare_parameter("max_fps",10.0)    # işleme hız sınırı

        model_path   = self.get_parameter("model_path").value
        self.conf    = self.get_parameter("confidence_threshold").value
        self.iou     = self.get_parameter("iou_threshold").value
        self.device  = self.get_parameter("device").value
        img_topic    = self.get_parameter("image_topic").value
        det_topic    = self.get_parameter("detection_topic").value
        self.pub_ann = self.get_parameter("publish_annotated_image").value
        ann_topic    = self.get_parameter("annotated_image_topic").value
        max_fps      = self.get_parameter("max_fps").value

        self.min_interval = 1.0 / max_fps  # saniye cinsinden minimum kare aralığı
        self._last_proc   = 0.0

        self.get_logger().info(f"Model yukleniyor: {model_path}")
        try:
            self.model = YOLO(model_path)
            self.model.to(self.device)
            self.get_logger().info(f"Model basariyla yuklendi. Cihaz: {self.device}")
        except Exception as e:
            self.get_logger().error(f"Model yuklenemedi: {e}")
            raise

        self.bridge = CvBridge()

        #QoS Profili (Gazebo / PX4 kamera topic'leriyle uyumlu)
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # Subscriber: /image/raw 
        self.sub_image = self.create_subscription(Image,img_topic,self.image_callback,qos,)
        self.get_logger().info(f"Subscriber olusturuldu: {img_topic}")

        self.pub_detection = self.create_publisher(String, det_topic, 10)
        self.get_logger().info(f"Publisher olusturuldu: {det_topic}")

        if self.pub_ann:
            self.pub_ann_img = self.create_publisher(Image, ann_topic, qos)
            self.get_logger().info(f"Annotated image publisher: {ann_topic}")

        self._frame_count     = 0
        self._detection_count = 0
        self._timer_stats = self.create_timer(10.0, self._log_stats)

        self.get_logger().info("Detection Node hazir. Goruntu bekleniyor...")

    def image_callback(self, msg: Image): #kameradan gelen görüntüyü işler.
      

        now = time.monotonic()
        if (now - self._last_proc) < self.min_interval:
            return  # FPS 
        self._last_proc = now
        self._frame_count += 1

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().warn(f"imgmsg_to_cv2 hatasi: {e}")
            return

        h, w = frame.shape[:2]

        try:
            results = self.model.predict(
                source=frame,
                conf=self.conf,
                iou=self.iou,
                device=self.device,
                verbose=False,
            )
        except Exception as e:
            self.get_logger().error(f"Modelde bir hata var: {e}")
            return

        detections = []
        result = results[0]

        for i, box in enumerate(result.boxes):
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf_score      = float(box.conf[0])
            cls_id          = int(box.cls[0])
            cls_name        = self.model.names.get(cls_id, f"class_{cls_id}")

            x_center = (x1 + x2) / 2.0
            y_center = (y1 + y2) / 2.0
            bw       = x2 - x1
            bh       = y2 - y1

            det = {
                "id":          i,
                "class_id":    cls_id,
                "class_name":  cls_name,
                "confidence":  round(conf_score, 4),
                "bbox": {
                    "x_center": round(x_center, 2),
                    "y_center": round(y_center, 2),
                    "width":    round(bw, 2),
                    "height":   round(bh, 2),
                    # Normalize 
                    "x_center_norm": round(x_center / w, 4),
                    "y_center_norm": round(y_center / h, 4),
                    "width_norm":    round(bw / w, 4),
                    "height_norm":   round(bh / h, 4),
                },
                "pixel": {
                    "u": int(x_center),
                    "v": int(y_center),
                },
                "image_size": {"width": w, "height": h},
            }
            detections.append(det)
            self._detection_count += 1

        #JSON mesajı oluşur ve yayınlar
        payload = {
            "header": {
                "stamp":    msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                "frame_id": msg.header.frame_id,
            },
            "detections": detections,
        }

        out_msg = String()
        out_msg.data = json.dumps(payload)
        self.pub_detection.publish(out_msg)

        # Anotasyonlu görüntü (görselleştirme)
        if self.pub_ann:
            annotated = self._draw_detections(frame.copy(), detections)
            try:
                ann_msg = self.bridge.cv2_to_imgmsg(annotated, encoding="bgr8")
                ann_msg.header = msg.header
                self.pub_ann_img.publish(ann_msg)
            except Exception as e:
                self.get_logger().warn(f"Annotated image publish hatasi: {e}")

    #yardımcı fonksiyonlar
    def _draw_detections(self, frame: np.ndarray, detections: list) -> np.ndarray:
        for det in detections:
            b    = det["bbox"]
            cx   = b["x_center"];  cy = b["y_center"]
            bw   = b["width"];     bh = b["height"]
            x1   = int(cx - bw / 2);  y1 = int(cy - bh / 2)
            x2   = int(cx + bw / 2);  y2 = int(cy + bh / 2)
            label = f"{det['class_name']} {det['confidence']:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                frame, label, (x1, max(y1 - 8, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2,
            )
        return frame

    def _log_stats(self):
        self.get_logger().info(
            f"[STATS] islenen kare: {self._frame_count} | "
            f"Toplam tespit: {self._detection_count}"
        )

def main(args=None):
    rclpy.init(args=args)
    node = DetectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Node kapatiliyor...")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()   