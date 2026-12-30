
import math
import yaml

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient

from nav2_msgs.action import NavigateToPose
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String


class RobotCommander(Node):

    def __init__(self):
        super().__init__('robot_commander')

        self.action_client = ActionClient(
            self,
            NavigateToPose,
            'navigate_to_pose'
        )

        self.yaml_path = (
            '/mnt/d/CODE/Robot_Task/config/places.yaml'
        )

        with open(self.yaml_path, 'r') as file:
            data = yaml.safe_load(file)

        self.places = {
            place['name']: place
            for place in data['places']
        }

        self.command_subscriber = self.create_subscription(
            String,
            '/commander/navigate',
            self.navigate_callback,
            10
        )

        self.get_logger().info(
            f"Loaded locations: {list(self.places.keys())}"
        )

        self.get_logger().info(
            "Listening for navigation commands on /commander/navigate"
        )

    def navigate_callback(self, msg):
        place_name = msg.data.strip().lower()

        self.get_logger().info(
            f"Received navigation request: {place_name}"
        )

        self.navigate(place_name)

    def navigate(self, place_name):

        if place_name not in self.places:
            self.get_logger().error(
                f"Unknown location: {place_name}"
            )
            return

        place = self.places[place_name]

        self.get_logger().info(
            f"Navigating to {place_name}"
        )

        if not self.action_client.wait_for_server(
            timeout_sec=10.0
        ):
            self.get_logger().error(
                "Nav2 action server not available"
            )
            return

        goal = NavigateToPose.Goal()

        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.get_clock().now().to_msg()

        goal.pose.pose.position.x = float(place['x'])
        goal.pose.pose.position.y = float(place['y'])

        yaw = float(place['yaw'])

        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)

        self.action_client.send_goal_async(goal).add_done_callback(
            self.goal_response_callback
        )

    def goal_response_callback(self, future):

        goal_handle = future.result()

        if not goal_handle.accepted:
            self.get_logger().error("Navigation goal rejected")
            return

        self.get_logger().info("Navigation goal accepted")

        goal_handle.get_result_async().add_done_callback(
            self.result_callback
        )

    def result_callback(self, future):

        result = future.result()

        if result.status == 4:
            self.get_logger().info("Destination reached!")
        else:
            self.get_logger().error(
                f"Navigation failed. Status: {result.status}"
            )


def main(args=None):
    rclpy.init(args=args)

    node = RobotCommander()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        node.get_logger().info("Commander stopped by user")

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

