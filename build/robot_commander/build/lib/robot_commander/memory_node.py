import json
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class ObjectMemory(Node):

    def __init__(self):
        super().__init__('object_memory')

        self.db_path = Path(
            '/mnt/d/CODE/Robot_Task/data/object_memory.db'
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(
            str(self.db_path),
            timeout=10
        )

        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA busy_timeout=10000")

        self.create_database()

        self.last_saved = {}
        self.save_interval = 3.0

        self.subscription = self.create_subscription(
            String,
            '/commander/localized_detections',
            self.detection_callback,
            10
        )

        self.get_logger().info(
            'Object memory initialized. SQLite database ready.'
        )

    def create_database(self):

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                color TEXT NOT NULL,
                area INTEGER,
                center_x INTEGER,
                center_y INTEGER,
                detected_at TEXT NOT NULL,
                object_label TEXT,
                width INTEGER,
                height INTEGER,
                map_x REAL,
                map_y REAL,
                room TEXT,
                confidence REAL
            )
        """)

        # Migrate existing databases without deleting old records.
        existing_columns = {
            row[1] for row in self.conn.execute(
                "PRAGMA table_info(detections)"
            ).fetchall()
        }

        new_columns = {
            "object_label": "TEXT",
            "width": "INTEGER",
            "height": "INTEGER",
            "map_x": "REAL",
            "map_y": "REAL",
            "room": "TEXT",
            "confidence": "REAL"
        }

        for column, definition in new_columns.items():
            if column not in existing_columns:
                self.conn.execute(
                    f"ALTER TABLE detections ADD COLUMN "
                    f"{column} {definition}"
                )

        self.conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_detection_color
            ON detections(color)
        """)

        self.conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_detection_time
            ON detections(detected_at)
        """)

        self.conn.commit()

    def detection_callback(self, msg):

        try:
            detections = json.loads(msg.data)

            if not isinstance(detections, list):
                raise ValueError("Detection message must contain a list")

            now = datetime.now(timezone.utc)
            timestamp = now.isoformat()

            saved_this_callback = set()

            for item in detections:

                if not isinstance(item, dict):
                    continue

                color = item.get('color')

                if color not in ('red', 'green', 'blue'):
                    continue

                if color in saved_this_callback:
                    continue

                area = item.get('area')

                if not isinstance(area, (int, float)) or area <= 0:
                    continue

                previous = self.last_saved.get(color)

                if previous and (
                    now - previous
                ).total_seconds() < self.save_interval:
                    continue

                # Map coordinates and room are populated later
                # by the object-localisation module.
                map_x = item.get('map_x')
                map_y = item.get('map_y')
                room = item.get('room')
                confidence = item.get('confidence')

                self.conn.execute("""
                    INSERT INTO detections (
                        color,
                        area,
                        center_x,
                        center_y,
                        detected_at,
                        object_label,
                        width,
                        height,
                        map_x,
                        map_y,
                        room,
                        confidence
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    color,
                    int(area),
                    item.get('center_x'),
                    item.get('center_y'),
                    timestamp,
                    item.get('object_label', f'{color}_region'),
                    item.get('width'),
                    item.get('height'),
                    map_x,
                    map_y,
                    room,
                    confidence
                ))

                saved_this_callback.add(color)

            self.conn.commit()

            for color in saved_this_callback:
                self.last_saved[color] = now

            if saved_this_callback:
                self.get_logger().info(
                    f'Saved detections: '
                    f'{", ".join(sorted(saved_this_callback))}'
                )

        except (ValueError, TypeError, sqlite3.Error) as error:
            self.get_logger().error(
                f'Memory processing error: {error}'
            )

    def destroy_node(self):

        if hasattr(self, 'conn'):
            self.conn.close()

        super().destroy_node()


def main(args=None):

    rclpy.init(args=args)
    node = ObjectMemory()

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
