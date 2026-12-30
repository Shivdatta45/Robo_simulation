import json
import cv2
import rclpy

from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge


class ObjectDetector(Node):

    def __init__(self):
        super().__init__('object_detector')

        self.bridge = CvBridge()

        # Configurable detection threshold
        self.declare_parameter('min_contour_area', 500.0)
        self.min_contour_area = float(
            self.get_parameter('min_contour_area').value
        )

        # HSV colour ranges
        self.colors = {
            'red': [
                ((0, 60, 50), (10, 255, 255)),
                ((170, 60, 50), (179, 255, 255))
            ],
            'green': [
                ((35, 60, 50), (90, 255, 255))
            ],
            'blue': [
                ((90, 60, 50), (135, 255, 255))
            ]
        }

        # Noise removal kernel
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (5, 5)
        )

        self.frame_count = 0
        self.last_detection_count = 0

        self.subscription = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10
        )

        self.publisher = self.create_publisher(
            String,
            '/commander/detections',
            10
        )

        self.get_logger().info(
            'Object detector initialized with HSV colour detection.'
        )

    def detect_color(self, hsv, color, ranges):

        combined_mask = None

        for lower, upper in ranges:
            mask = cv2.inRange(hsv, lower, upper)

            if combined_mask is None:
                combined_mask = mask
            else:
                combined_mask = cv2.bitwise_or(
                    combined_mask, mask
                )

        # Remove small noise
        combined_mask = cv2.morphologyEx(
            combined_mask,
            cv2.MORPH_OPEN,
            self.kernel
        )

        # Fill small gaps in detected regions
        combined_mask = cv2.morphologyEx(
            combined_mask,
            cv2.MORPH_CLOSE,
            self.kernel
        )

        contours, _ = cv2.findContours(
            combined_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        results = []

        for contour in contours:

            area = cv2.contourArea(contour)

            if area < self.min_contour_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)

            box_area = w * h
            fill_ratio = area / box_area

            if w < 5 or h < 5:
                continue
             
            if w / h > 5.0 or h / w > 5.0:
                continue

            results.append({
                'color': color,
                'object_label': f'{color}_region',
                'area': int(area),
                'center_x': int(x + w / 2),
                'center_y': int(y + h / 2),
                'width': int(w),
                'height': int(h),
                'x': int(x),
                'y': int(y),
                'aspect_ratio': round(w / h, 2),
                'fill_ratio': round(fill_ratio, 2),
                'confidence': round(min(area / 5000.0, 1.0), 2)
            })

        return results

    def image_callback(self, msg):

        try:
            frame = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='bgr8'
            )

            # Reduce image noise
            blurred = cv2.GaussianBlur(
                frame, (5, 5), 0
            )

            hsv = cv2.cvtColor(
                blurred,
                cv2.COLOR_BGR2HSV
            )

            image_height, image_width = frame.shape[:2]
            detections = []

            for color, ranges in self.colors.items():

                color_results = self.detect_color(
                    hsv, color, ranges
                )
                for detection in color_results:
                    detection['image_width'] = image_width
                    detection['image_height'] = image_height

                detections.extend(color_results)

            # Publish detections in the existing JSON list format
            output = String()
            output.data = json.dumps(detections)

            self.publisher.publish(output)

            self.frame_count += 1
            self.last_detection_count = len(detections)

            self.get_logger().info(
                f'Frames processed: {self.frame_count}, '
                f'detections in latest frame: '
                f'{self.last_detection_count}',
                throttle_duration_sec=5.0
            )

        except Exception as error:
            self.get_logger().error(
                f'Image processing error: {error}'
            )


def main(args=None):

    rclpy.init(args=args)
    node = ObjectDetector()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
