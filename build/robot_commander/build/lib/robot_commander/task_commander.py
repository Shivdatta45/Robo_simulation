
import json
import math
import time
import yaml

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient

from nav2_msgs.action import NavigateToPose
from action_msgs.msg import GoalStatus

from robot_commander.task_parser import parse_command


class TaskCommander(Node):

    def __init__(self):
        super().__init__('task_commander')

        self.nav_client = ActionClient(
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
            p['name']: p for p in data['places']
        }

        self.get_logger().info(
            'Task Commander connected to Nav2'
        )

    def validate_plan(self, plan):

        if not isinstance(plan, dict):
            return False

        actions = plan.get('actions')

        if not isinstance(actions, list) or not actions:
            return False

        for action in actions:

            if not isinstance(action, dict):
                return False

            kind = action.get('action')

            if kind == 'navigate_to':
                if set(action.keys()) != {'action', 'place'}:
                    return False
                if action['place'] not in self.places:
                    return False

            elif kind == 'return_home':
                if set(action.keys()) != {'action'}:
                    return False

            elif kind == 'wait':
                seconds = action.get('seconds')
                if set(action.keys()) != {'action', 'seconds'}:
                    return False
                if (
                    not isinstance(seconds, int)
                    or isinstance(seconds, bool)
                    or not 1 <= seconds <= 300
                ):
                    return False

            elif kind == 'report':
                if set(action.keys()) != {'action', 'text'}:
                    return False
                if not isinstance(action['text'], str):
                    return False

            else:
                return False

        return True

    def navigate_to(self, place_name):

        place = self.places[place_name]

        self.get_logger().info(
            f'Waiting for Nav2 to navigate to {place_name}'
        )

        if not self.nav_client.wait_for_server(timeout_sec=10.0):
            print('ERROR: Nav2 action server unavailable.')
            return False

        goal = NavigateToPose.Goal()

        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.get_clock().now().to_msg()

        goal.pose.pose.position.x = float(place['x'])
        goal.pose.pose.position.y = float(place['y'])

        yaw = float(place['yaw'])

        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)

        goal_future = self.nav_client.send_goal_async(goal)

        rclpy.spin_until_future_complete(self, goal_future)

        goal_handle = goal_future.result()

        if goal_handle is None or not goal_handle.accepted:
            print('Navigation goal rejected.')
            return False

        print('Navigation goal accepted. Waiting for result...')

        result_future = goal_handle.get_result_async()

        rclpy.spin_until_future_complete(self, result_future)

        result = result_future.result()

        if result is not None and result.status == GoalStatus.STATUS_SUCCEEDED:
            print(f'Navigation successful: {place_name}')
            return True

        print(f'Navigation failed for {place_name}.')
        return False

    def execute_plan(self, plan):

        print('\nGenerated plan:')
        print(json.dumps(plan, indent=4))

        if 'error' in plan:
            print('\nCommand rejected:', plan['error'])
            return

        if not self.validate_plan(plan):
            print('\nPlan rejected: validation failed.')
            return

        print('\nPlan validation successful.')

        approval = input(
            '\nApprove this complete plan? (yes/no): '
        ).strip().lower()

        if approval != 'yes':
            print('Plan cancelled. No actions executed.')
            return

        print('\nExecuting approved plan...')

        for index, action in enumerate(plan['actions'], start=1):

            kind = action['action']

            print(f'\nExecuting action {index}: {kind}')

            if kind == 'navigate_to':
                success = self.navigate_to(action['place'])

                if not success:
                    print('Mission stopped because navigation failed.')
                    return

            elif kind == 'return_home':
                success = self.navigate_to('home')

                if not success:
                    print('Mission stopped because navigation failed.')
                    return

            elif kind == 'wait':
                seconds = action['seconds']
                print(f'Waiting for {seconds} seconds...')
                time.sleep(seconds)
                print('Wait completed.')

            elif kind == 'report':
                print('\nCommander Status Report')
                print('-----------------------')
                print('Task Commander: Running')
                print('Plan validation: Successful')
                print('Navigation: Action server integration enabled')
                print('Physical robot status: Based on mission results only.')
                print('Report:', action['text'])

        print('\nMission completed successfully.')

    def process_commands(self):

        while rclpy.ok():

            command = input(
                '\nEnter robot command (type exit to quit): '
            )

            if command.strip().lower() == 'exit':
                break

            plan = parse_command(command)
            self.execute_plan(plan)


def main(args=None):

    rclpy.init(args=args)
    node = TaskCommander()

    try:
        node.process_commands()

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

