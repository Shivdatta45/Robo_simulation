import json

import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener


class ObjectLocalizer(Node):

    def __init__(self):
        super().__init__('object_localizer')

        self.bridge = CvBridge()
        self.depth_msg = None
        self.camera_info = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(
            String, '/commander/detections', self.detections_callback, 10)
        self.create_subscription(
            Image, '/camera/depth/image_raw', self.depth_callback, 10)
        self.create_subscription(
            CameraInfo, '/camera/camera_info', self.info_callback, 10)

        self.publisher = self.create_publisher(
            String, '/commander/localized_detections', 10)

    def depth_callback(self, msg):
        self.depth_msg = msg

    def info_callback(self, msg):
        self.camera_info = msg

    def detections_callback(self, msg):
        if self.depth_msg is None or self.camera_info is None:
            self.get_logger().warn(
                'Waiting for depth image and camera info',
                throttle_duration_sec=2.0)
            return

        # Accepts a list, {"detections": [...]} or a single detection
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError as error:
            self.get_logger().error(f'Invalid detection JSON: {error}')
            return

        if isinstance(data, list):
            detections = data
        elif isinstance(data, dict):
            detections = data.get('detections', [data])
        else:
            self.get_logger().error('Unsupported detection format')
            return

        transform = self.lookup_camera_transform()
        if transform is None:
            return

        depth = self.bridge.imgmsg_to_cv2(
            self.depth_msg, desired_encoding='passthrough')

        localized = []
        for detection in detections:
            point = self.to_camera_point(detection, depth)
            if point is None:
                continue
            x, y, z = self.transform_point(point, transform)
            localized.append(
                {**detection, 'map_x': x, 'map_y': y, 'map_z': z})

        # Keep the same outer structure as the input
        if isinstance(data, list):
            result = localized
        elif 'detections' in data:
            result = {**data, 'detections': localized}
        elif localized:
            result = localized[0]
        else:
            return

        self.publisher.publish(String(data=json.dumps(result)))

    def to_camera_point(self, detection, depth):
        try:
            u = int(round(float(detection['center_x'])))
            v = int(round(float(detection['center_y'])))
        except (KeyError, TypeError, ValueError, OverflowError):
            self.get_logger().warn('Detection has no valid center_x/center_y')
            return None

        height, width = depth.shape[:2]
        if not (0 <= u < width and 0 <= v < height):
            self.get_logger().warn(f'Pixel ({u}, {v}) is outside the image')
            return None

        z = float(depth[v, u])
        if self.depth_msg.encoding == '16UC1':
            z /= 1000.0  # millimetres to metres

        if not np.isfinite(z) or z <= 0.0:
            self.get_logger().warn(f'No valid depth at ({u}, {v})')
            return None

        k = self.camera_info.k
        fx, fy, cx, cy = k[0], k[4], k[2], k[5]
        if fx == 0.0 or fy == 0.0:
            self.get_logger().warn('Camera intrinsics are not set')
            return None

        return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z])

    def lookup_camera_transform(self):
        frame = self.depth_msg.header.frame_id
        stamp = Time.from_msg(self.depth_msg.header.stamp)
        try:
            return self.tf_buffer.lookup_transform('map', frame, stamp)
        except TransformException:
            pass

        try:
            # Fall back to the latest available transform
            return self.tf_buffer.lookup_transform('map', frame, Time())
        except TransformException as error:
            self.get_logger().warn(
                f'No transform from {frame} to map: {error}',
                throttle_duration_sec=2.0)
            return None

    @staticmethod
    def transform_point(point, transform):
        t = transform.transform.translation
        q = transform.transform.rotation

        # Rotate by the quaternion, then translate
        q_vec = np.array([q.x, q.y, q.z])
        cross = 2.0 * np.cross(q_vec, point)
        rotated = point + q.w * cross + np.cross(q_vec, cross)
        result = rotated + np.array([t.x, t.y, t.z])
        return result.tolist()


def main(args=None):
    rclpy.init(args=args)
    node = ObjectLocalizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
