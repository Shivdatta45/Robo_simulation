import json
import math
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient

from nav2_msgs.action import NavigateToPose
from std_msgs.msg import String


ROOT = Path("/mnt/d/CODE/Robot_Task")
DB = ROOT / "data" / "object_memory.db"
PLACES_FILE = ROOT / "config" / "places.yaml"


class PlanExecutor(Node):

    def __init__(self):
        super().__init__("plan_executor")

        with open(PLACES_FILE, "r") as file:
            data = yaml.safe_load(file)

        self.places = {
            p["name"]: p for p in data["places"]
        }

        self.action_client = ActionClient(
            self, NavigateToPose, "navigate_to_pose"
        )

        self.status_publisher = self.create_publisher(
            String, "/commander/status", 10
        )

        self.latest_detections = []
        self.last_detection_time = None

        self.detection_subscription = self.create_subscription(
            String,
            "/commander/detections",
            self.detection_callback,
            10
        )

        # Ignore plans approved before this executor started.
        self.started_at = datetime.now(timezone.utc).isoformat()

        self.active_plan = None
        self.actions = []
        self.action_index = 0
        self.goal_handle = None
        self.wait_until = None
        self.busy = False
        self.execution_started_monotonic = None

        # Navigation retry and stale-callback protection.
        self.navigation_token = 0
        self.navigation_attempt = 0
        self.navigation_place = None
        self.cancel_in_progress = False

        self.timer = self.create_timer(0.5, self.check_database)

        self.get_logger().info("FastAPI plan executor started.")
        self.get_logger().info(
            f"Available places: {list(self.places.keys())}"
        )
        self.get_logger().info(
            "Waiting for approved plans in SQLite."
        )

    def connect(self):
        conn = sqlite3.connect(DB, timeout=5)
        conn.row_factory = sqlite3.Row
        return conn

    def update_status(self, plan_id, status):
        with self.connect() as conn:
            conn.execute(
                "UPDATE plans SET status = ? WHERE id = ?",
                (status, plan_id)
            )
            conn.execute(
                "UPDATE command_history SET status = ? WHERE plan_id = ?",
                (status, plan_id)
            )

    def detection_callback(self, message):
        try:
            detections = json.loads(message.data)

            if not isinstance(detections, list):
                raise ValueError("Detection message must be a JSON list")

            valid_detections = []

            for item in detections:
                if not isinstance(item, dict):
                    continue

                color = item.get("color")
                area = item.get("area")

                if color not in {"red", "green", "blue"}:
                    continue

                if not isinstance(area, (int, float)) or area <= 0:
                    continue

                valid_detections.append(item)

            self.latest_detections = valid_detections
            self.last_detection_time = time.monotonic()

        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self.get_logger().warning(
                f"Invalid camera detection message: {error}"
            )

    def publish_status(self, status=None):
        if not self.active_plan:
            return

        action = None
        if 0 <= self.action_index < len(self.actions):
            action = self.actions[self.action_index]

        message = String()
        message.data = json.dumps({
            "plan_id": self.active_plan,
            "status": status or "executing",
            "action_index": self.action_index,
            "total_actions": len(self.actions),
            "current_action": action,
            "navigation_attempt": self.navigation_attempt,
            "timestamp": datetime.now(timezone.utc).isoformat()
        })

        self.status_publisher.publish(message)

    def check_database(self):
        # Check cancellation of the currently executing plan.
        if self.active_plan:
            with self.connect() as conn:
                row = conn.execute(
                    "SELECT status FROM plans WHERE id = ?",
                    (self.active_plan,)
                ).fetchone()

            if row and row["status"] in ("cancelled", "cancel_requested"):
                self.handle_cancellation()
                return

            if self.wait_until is not None:
                if time.monotonic() >= self.wait_until:
                    self.wait_until = None
                    self.action_index += 1
                    self.execute_next_action()
                return

            return

        if self.busy:
            return

        # Atomically claim one approved plan.
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")

            row = conn.execute(
                """
                SELECT * FROM plans
                WHERE status = 'approved'
                AND created_at >= ?
                ORDER BY created_at ASC
                LIMIT 1
                """,
                (self.started_at,)
            ).fetchone()

            if row is None:
                return

            conn.execute(
                "UPDATE plans SET status = 'executing' WHERE id = ?",
                (row["id"],)
            )
            conn.execute(
                "UPDATE command_history SET status = 'executing' WHERE plan_id = ?",
                (row["id"],)
            )

        self.active_plan = row["id"]
        self.busy = True
        self.execution_started_monotonic = time.monotonic()

        execution_started_at = datetime.now(timezone.utc).isoformat()

        with self.connect() as conn:
            conn.execute(
                "UPDATE plans SET execution_started_at = ? WHERE id = ?",
                (execution_started_at, self.active_plan)
            )

        self.publish_status("executing")

        try:
            self.actions = json.loads(row["actions"])
            self.validate_plan(self.actions)

            with self.connect() as conn:
                conn.execute(
                    "UPDATE plans SET action_count = ? WHERE id = ?",
                    (len(self.actions), self.active_plan)
                )

            self.action_index = 0

            self.get_logger().info(
                f"[{self.active_plan}] Approved plan claimed: "
                f"{row['command']}"
            )

            self.execute_next_action()

        except Exception as error:
            self.get_logger().error(
                f"[{self.active_plan}] Plan rejected: {error}"
            )
            self.finish_plan("failed")

    def validate_plan(self, actions):
        if not isinstance(actions, list) or not actions:
            raise ValueError("Plan must contain at least one action")

        allowed = {
            "navigate_to", "return_home",
            "wait", "report", "find_object"
        }

        for action in actions:
            if not isinstance(action, dict):
                raise ValueError("Each action must be an object")

            name = action.get("action")

            if name not in allowed:
                raise ValueError(f"Unknown action: {name}")

            if name == "navigate_to":
                place = action.get("place")
                if place not in self.places:
                    raise ValueError(f"Unknown place: {place}")

            if name == "wait":
                seconds = action.get("seconds")
                if not isinstance(seconds, int) or not 1 <= seconds <= 300:
                    raise ValueError("Wait must be between 1 and 300 seconds")

            if name == "report" and not isinstance(
                action.get("text"), str
            ):
                raise ValueError("Report text is required")

            if name == "find_object" and not isinstance(
                action.get("description"), str
            ):
                raise ValueError("Object description is required")

    def execute_next_action(self):
        if not self.active_plan:
            return

        if self.action_index >= len(self.actions):
            self.finish_plan("completed")
            return

        action = self.actions[self.action_index]
        name = action["action"]

        self.get_logger().info(
            f"[{self.active_plan}] "
            f"Action {self.action_index + 1}/{len(self.actions)}: {action}"
        )

        self.publish_status("executing")

        if name == "navigate_to":
            self.navigate(action["place"])

        elif name == "return_home":
            self.navigate("home")

        elif name == "wait":
            self.wait_until = time.monotonic() + action["seconds"]
            self.get_logger().info(
                f"[{self.active_plan}] Waiting {action['seconds']} seconds"
            )
            self.publish_status("waiting")

        elif name == "report":
            self.get_logger().info(
                f"[{self.active_plan}] REPORT: {action['text']}"
            )
            self.action_index += 1
            self.execute_next_action()

        elif name == "find_object":
            self.report_object_memory(action["description"])
            self.action_index += 1
            self.execute_next_action()

    def navigate(self, place_name):
        self.navigation_token += 1
        self.navigation_attempt = 0
        self.navigation_place = place_name
        self.goal_handle = None
        self.cancel_in_progress = False

        self.send_navigation_goal(
            self.navigation_token,
            self.active_plan,
            self.action_index
        )

    def navigation_is_current(self, plan_id, action_index, token):
        return (
            self.active_plan == plan_id
            and self.action_index == action_index
            and self.navigation_token == token
        )

    def send_navigation_goal(self, token, plan_id, action_index):
        if not self.navigation_is_current(plan_id, action_index, token):
            return

        self.navigation_attempt += 1
        attempt = self.navigation_attempt

        if not self.action_client.wait_for_server(timeout_sec=2.0):
            self.retry_navigation(
                "Nav2 action server unavailable",
                plan_id, action_index, token
            )
            return

        place = self.places[self.navigation_place]

        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = float(place["x"])
        goal.pose.pose.position.y = float(place["y"])

        yaw = float(place["yaw"])
        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)

        self.get_logger().info(
            f"[{plan_id}] Sending Nav2 goal to {self.navigation_place} "
            f"(attempt {attempt}/2)"
        )
        self.publish_status("navigating")

        future = self.action_client.send_goal_async(goal)
        future.add_done_callback(
            lambda f: self.goal_response_callback(
                f, plan_id, action_index, token
            )
        )

    def retry_navigation(self, reason, plan_id, action_index, token):
        if not self.navigation_is_current(plan_id, action_index, token):
            return

        self.goal_handle = None

        if self.navigation_attempt < 2:
            self.get_logger().warning(
                f"[{plan_id}] {reason}. Retrying navigation once."
            )
            self.publish_status("navigation_retry")
            self.send_navigation_goal(token, plan_id, action_index)
        else:
            self.get_logger().error(
                f"[{plan_id}] Navigation failed after 2 attempts: {reason}"
            )
            self.finish_plan("failed")

    def goal_response_callback(
        self, future, plan_id, action_index, token
    ):
        try:
            goal_handle = future.result()

            if not self.navigation_is_current(
                plan_id, action_index, token
            ):
                if goal_handle.accepted:
                    goal_handle.cancel_goal_async()
                return

            self.goal_handle = goal_handle

            if not goal_handle.accepted:
                self.retry_navigation(
                    "Nav2 rejected the goal",
                    plan_id, action_index, token
                )
                return

            self.get_logger().info(
                f"[{plan_id}] Nav2 goal accepted"
            )

            result_future = goal_handle.get_result_async()
            result_future.add_done_callback(
                lambda f: self.navigation_result_callback(
                    f, plan_id, action_index, token
                )
            )

        except Exception as error:
            self.retry_navigation(
                f"Goal submission error: {error}",
                plan_id, action_index, token
            )

    def navigation_result_callback(
        self, future, plan_id, action_index, token
    ):
        if not self.navigation_is_current(
            plan_id, action_index, token
        ):
            return

        try:
            result = future.result()

            if result.status == 4:
                self.get_logger().info(
                    f"[{plan_id}] Navigation succeeded"
                )
                self.goal_handle = None
                self.navigation_place = None
                self.action_index += 1
                self.execute_next_action()
            else:
                self.retry_navigation(
                    f"Navigation failed with status {result.status}",
                    plan_id, action_index, token
                )

        except Exception as error:
            self.retry_navigation(
                f"Navigation result error: {error}",
                plan_id, action_index, token
            )

    def report_object_memory(self, description):
        description = description.strip().lower()
        words = description.split()

        colors = {"red", "green", "blue"}
        color = next((word for word in words if word in colors), None)

        if not description:
            self.get_logger().warning(
                "Object search skipped: empty description."
            )
            return

        # This detector identifies colour regions, not object categories.
        if color is None:
            self.get_logger().warning(
                f"[{self.active_plan}] Cannot identify '{description}'. "
                "Current detector supports colour regions only "
                "(red, green, blue), not semantic object recognition."
            )
            return

        # Check whether a matching camera detection is recent.
        live_detection = None

        if self.last_detection_time is not None:
            detection_age = time.monotonic() - self.last_detection_time

            if detection_age <= 2.0:
                candidates = [
                    item for item in self.latest_detections
                    if item.get("color") == color
                ]

                if candidates:
                    live_detection = max(
                        candidates,
                        key=lambda item: item.get("area", 0)
                    )

        if live_detection:
            self.get_logger().info(
                f"[{self.active_plan}] LIVE {color} colour region detected. "
                f"Detection: {live_detection}. "
                "Specific object identity is not verified."
            )
            self.publish_status("colour_region_detected")
            return

        # Historical memory is not proof of current presence.
        try:
            with self.connect() as conn:
                row = conn.execute(
                    """
                    SELECT color, area, detected_at, map_x, map_y, room
                    FROM detections
                    WHERE color = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (color,)
                ).fetchone()

            if row:
                self.get_logger().info(
                    f"[{self.active_plan}] No recent live {color} "
                    f"region detected. Previous colour memory: {dict(row)}"
                )
            else:
                self.get_logger().info(
                    f"[{self.active_plan}] No live detection or stored "
                    f"memory found for {color}."
                )

        except sqlite3.Error as error:
            self.get_logger().error(
                f"Colour memory lookup failed: {error}"
            )

    def handle_cancellation(self):
        if not self.active_plan or self.cancel_in_progress:
            return

        plan_id = self.active_plan
        token = self.navigation_token

        self.cancel_in_progress = True
        self.get_logger().warning(
            f"[{plan_id}] Cancellation requested"
        )

        self.wait_until = None
        self.publish_status("cancelling")

        if self.goal_handle:
            future = self.goal_handle.cancel_goal_async()
            future.add_done_callback(
                lambda f: self.cancel_result_callback(f, plan_id, token)
            )
        else:
            self.finish_plan("cancelled")

    def cancel_result_callback(self, future, plan_id, token):
        if self.active_plan != plan_id:
            return

        try:
            response = future.result()
        except Exception as error:
            self.get_logger().error(
                f"Cancellation response error: {error}"
            )
            self.cancel_in_progress = False
            self.publish_status("executing")
            return

        if self.navigation_token != token:
            return

        if not response.goals_canceling:
            self.get_logger().warning(
                f"[{plan_id}] Nav2 did not confirm cancellation. "
                "The navigation goal may still be active."
            )
            self.cancel_in_progress = False
            self.publish_status("executing")
            return

        self.goal_handle = None
        self.finish_plan("cancelled")

    def finish_plan(self, status):
        plan_id = self.active_plan

        if plan_id:
            duration_ms = None

            if self.execution_started_monotonic is not None:
                duration_ms = round(
                    (time.monotonic() - self.execution_started_monotonic)
                    * 1000,
                    2
                )

            action_count = (
                len(self.actions)
                if isinstance(self.actions, list)
                else 0
            )

            self.update_status(plan_id, status)

            with self.connect() as conn:
                conn.execute(
                    """
                    UPDATE plans
                    SET execution_duration_ms = ?,
                        action_count = COALESCE(action_count, ?)
                    WHERE id = ?
                    """,
                    (duration_ms, action_count, plan_id)
                )

            self.get_logger().info(
                f"[{plan_id}] Execution metrics: "
                f"duration_ms={duration_ms}, "
                f"action_count={action_count}"
            )

            self.publish_status(status)
            self.get_logger().info(
                f"[{plan_id}] Plan finished with status: {status}"
            )

        # Invalidate outstanding navigation callbacks.
        self.navigation_token += 1
        self.navigation_attempt = 0
        self.navigation_place = None
        self.cancel_in_progress = False

        self.active_plan = None
        self.actions = []
        self.action_index = 0
        self.goal_handle = None
        self.wait_until = None
        self.busy = False
        self.execution_started_monotonic = None


def main(args=None):
    rclpy.init(args=args)
    node = PlanExecutor()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Plan executor stopped")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
