import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    # Package paths
    robot_commander_dir = get_package_share_directory('robot_commander')
    turtlebot3_gazebo_dir = get_package_share_directory('turtlebot3_gazebo')
    gazebo_ros_dir = get_package_share_directory('gazebo_ros')

    # The TurtleBot3 publisher launch reads this to pick the URDF
    os.environ['TURTLEBOT3_MODEL'] = 'waffle'

    # Lets Gazebo resolve model://turtlebot3_house and the TurtleBot3 meshes
    os.environ['GAZEBO_MODEL_PATH'] = os.pathsep.join(filter(None, [
        os.environ.get('GAZEBO_MODEL_PATH'),
        os.path.join(turtlebot3_gazebo_dir, 'models'),
    ]))

    # World and model
    world = os.path.join(
        turtlebot3_gazebo_dir, 'worlds', 'turtlebot3_house.world')
    model = os.path.join(
        robot_commander_dir, 'models', 'waffle_rgbd', 'model.sdf')

    # Gazebo server and client
    gzserver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gazebo_ros_dir, 'launch', 'gzserver.launch.py')),
        launch_arguments={'world': world}.items()
    )
    gzclient = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gazebo_ros_dir, 'launch', 'gzclient.launch.py'))
    )

    # Robot state publisher from turtlebot3_gazebo
    robot_state_publisher = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(turtlebot3_gazebo_dir, 'launch',
                         'robot_state_publisher.launch.py')),
        launch_arguments={'use_sim_time': 'true'}.items()
    )

    # Spawn the custom RGB-D Waffle
    spawn_robot = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=[
            '-entity', 'waffle',
            '-file', model,
            '-x', '-2.0',
            '-y', '-0.5',
        ],
        output='screen'
    )

    return LaunchDescription([
        gzserver,
        gzclient,
        robot_state_publisher,
        spawn_robot,
    ])
