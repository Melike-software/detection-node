import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import os

class VideoPublisher(Node):
    def __init__(self):
        super().__init__('video_publisher_node')
        self.publisher_ = self.create_publisher(Image, '/image/raw', 10)
        self.bridge = CvBridge()
        
        
        self.video_path = '/mnt/c/Users/Asus/OneDrive/Desktop/duba fotoları/vsdeneme.mp4'
       

        self.cap = cv2.VideoCapture(self.video_path)
        
        if not self.cap.isOpened():
            self.get_logger().error(f'HATA: Video bulunamadı! Yol doğru mu kanka?: {self.video_path}')
            return
            
        # Video FPS'ine göre zamanlayıcı ayarla (30 FPS ise 0.033 saniye)
        self.timer = self.create_timer(0.033, self.timer_callback)
        self.get_logger().info(f'Video yayini başladı: {self.video_path}')

    def timer_callback(self):
        ret, frame = self.cap.read()
        if ret:
            msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
            self.publisher_.publish(msg)
        else:
            # Video bitince başa sar (sonsuz döngü)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

def main(args=None):
    rclpy.init(args=args)
    node = VideoPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()
    
if __name__ == '__main__':
    main()