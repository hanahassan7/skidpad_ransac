"""Module providing a function printing python version."""
# import time
import rclpy
from rclpy.node import Node
from planning_skidpad.SkidPadPathPlanningClass import SendPath
import numpy as np
import matplotlib.pyplot as plt
import math
from nav_msgs.msg import Odometry
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
from asurt_msgs.msg import Landmark, LandmarkArray
from visualization_msgs.msg import MarkerArray, Marker
from tf_transformations import euler_from_quaternion

# import threading

# Cone type codes used throughout this node and by SendPath.getPath().
# NOTE: replace with a shared ConeTypes enum if one already exists in your
# codebase (e.g. from asurt_msgs / a common types module) - kept as plain
# ints here to avoid introducing an import that may not exist yet.
BLUE = 0
YELLOW = 1
ORANGE_SMALL = 2
ORANGE_BIG = 3
UNKNOWN = 4

# asurt_msgs/Landmark.type -> internal cone code (FakeSLAM output).
LANDMARK_TO_CONE = {
    Landmark.BLUE_CONE: BLUE,
    Landmark.YELLOW_CONE: YELLOW,
    Landmark.ORANGE_CONE: ORANGE_SMALL,
    Landmark.LARGE_CONE: ORANGE_BIG,
    Landmark.CONE_TYPE_UNKNOWN: UNKNOWN,
}

# Marker.scale.z (height) threshold separating large orange cones (~0.505 m)
# from small orange / yellow / blue cones (~0.325 m). Determined empirically
# from recorded perception data.
LARGE_CONE_HEIGHT_THRESHOLD = 0.4

# ──────────────────────────────────────────────────────────────────────────────
# STRESS-TEST FLAGS (temporary – remove before production)
# ──────────────────────────────────────────────────────────────────────────────
# Set to True to drop all ORANGE_BIG cones from the perception input.
STRESS_TEST_REMOVE_BIG_ORANGE: bool = False
# Set to True to drop ALL cones from the perception input.
STRESS_TEST_REMOVE_ALL_CONES: bool = False


class SkidPadPathPlannerNode(Node):  # type: ignore[misc]
    """
    Class for generating a path for the skidpad.

    Attributes:
        pathGen (SendPath): The path generation object.
        finalPath (Path): The final path to be published.
        state (Odometry): The current state of the vehicle.
        conePositions (np.array): The positions of the cones.
    """

    def __init__(self) -> None:
        """
        Constructor for the SkidPadPathPlannerNode class.

        Args:
            None

        Returns:
            None
        """
        super().__init__("skidPadPathPlannerNode")
        # Get parameters
        self.declare_parameters(
            namespace="",
            parameters=[
                ("pathTopic", rclpy.Parameter.Type.STRING),
                ("conesTopic", rclpy.Parameter.Type.STRING),
                ("stateTopic", rclpy.Parameter.Type.STRING),
            ],
        )
        pathTopic = self.get_parameter("pathTopic").get_parameter_value().string_value
        conesTopic = self.get_parameter("conesTopic").get_parameter_value().string_value
        stateTopic = self.get_parameter("stateTopic").get_parameter_value().string_value

        # Publishers
        self.pathPub = self.create_publisher(Path, pathTopic, 10)

        # Subscriptions
        # FakeSLAM publishes asurt_msgs/LandmarkArray in the "map" frame.
        self.create_subscription(LandmarkArray, conesTopic, self.listenerCallback, 10)
        self.create_subscription(Odometry, stateTopic, self.stateCallback, 10)

        # Initialize variables
        self.pathGen = SendPath()
        self.finalPath = Path()
        self.state = Odometry()
        self._odom_received = False
        self.conePositions = np.empty((0, 3))
        self.current_path_array = np.empty((0, 2))
        # self.timeStart = 0.0
        # self.timeStep = 0.0

        # Initialize matplotlib for real-time debugging
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.fig.canvas.manager.set_window_title("Skidpad Path Planner Debug")
        plt.show(block=False)

    def stateCallback(self, state: Odometry) -> None:
        """
        Callback function for handling state updates.

        Args:
            state (Odometry): The new state information.

        Returns:
            None
        """
        # Update the current state
        self.state = state
        self._odom_received = True
        if hasattr(self, 'current_path_array'):
            self.update_plot(self.current_path_array)

    def classifyCone(self, marker: Marker) -> int:
        """
        Determine a cone's type from its color and physical size, rather
        than trusting marker.type (which encodes the RViz rendering shape,
        e.g. CYLINDER, and is unrelated to cone class).

        Args:
            marker (Marker): A single cone marker.

        Returns:
            int: One of BLUE, YELLOW, ORANGE_BIG, ORANGE_SMALL, or UNKNOWN.
                 Returns None if the marker should be skipped entirely
                 (e.g. a white/artifact marker).
        """
        r, g, b = marker.color.r, marker.color.g, marker.color.b

        # Skip white markers (possibly artifacts or ignored markers)
        if r > 0.95 and g > 0.95 and b > 0.95:
            return None

        if g > 0.8:  # Yellow Cone
            return YELLOW
        if b > 0.8 and g < 0.4 and r < 0.4:  # Blue Cone
            return BLUE
        if marker.scale.z > LARGE_CONE_HEIGHT_THRESHOLD:  # Large Orange Cone (by size)
            return ORANGE_BIG
        if r > 0.8 and 0.2 < g < 0.8 and b < 0.4:  # Small Orange Cone (by color)
            return ORANGE_SMALL

        return UNKNOWN

    # ──────────────────────────────────────────────────────────────────────
    # STRESS-TEST HELPER  (temporary – remove before production)
    # ──────────────────────────────────────────────────────────────────────
    def _remove_big_orange_cones(self, cone_positions: np.ndarray) -> np.ndarray:
        """
        **Stress-test utility** – strips all ORANGE_BIG cones from *cone_positions*.

        Enabled only when the module-level flag
        ``STRESS_TEST_REMOVE_BIG_ORANGE`` is ``True``.

        Args:
            cone_positions (np.ndarray): Shape (N, 3) array of
                [global_x, global_y, cone_type] rows.

        Returns:
            np.ndarray: A filtered copy with no ORANGE_BIG rows, or the
            original array unchanged when the flag is ``False``.
        """
        if not STRESS_TEST_REMOVE_BIG_ORANGE or cone_positions.size == 0:
            return cone_positions

        mask = cone_positions[:, 2] != ORANGE_BIG
        filtered = cone_positions[mask]
        removed = int(np.sum(~mask))
        if removed:
            self.get_logger().warn(
                f"[STRESS TEST] Removed {removed} ORANGE_BIG cone(s). "
                "Remaining cones: %d" % len(filtered)
            )
        return filtered

    def _remove_all_cones(self, cone_positions: np.ndarray) -> np.ndarray:
        """
        **Stress-test utility** – completely clears the cone positions array.

        Enabled only when the module-level flag
        ``STRESS_TEST_REMOVE_ALL_CONES`` is ``True``.
        """
        if not STRESS_TEST_REMOVE_ALL_CONES or cone_positions.size == 0:
            return cone_positions

        self.get_logger().warn(
            f"[STRESS TEST] Dropped all {len(cone_positions)} cone(s). "
            "Remaining cones: 0"
        )
        return np.empty((0, 3))

    def update_plot(self, path: np.ndarray) -> None:
        """
        Updates the real-time matplotlib visualization.
        """
        self.ax.clear()
        
        # Plot cones
        if self.conePositions.size > 0:
            blues = self.conePositions[self.conePositions[:, 2] == BLUE]
            yellows = self.conePositions[self.conePositions[:, 2] == YELLOW]
            small_oranges = self.conePositions[self.conePositions[:, 2] == ORANGE_SMALL]
            big_oranges = self.conePositions[self.conePositions[:, 2] == ORANGE_BIG]
            
            if blues.size > 0:
                self.ax.scatter(blues[:, 0], blues[:, 1], c='blue', marker='^', label='Blue')
            if yellows.size > 0:
                self.ax.scatter(yellows[:, 0], yellows[:, 1], c='y', marker='^', label='Yellow')
            if small_oranges.size > 0:
                self.ax.scatter(small_oranges[:, 0], small_oranges[:, 1], c='orange', marker='^', label='Small Orange')
            if big_oranges.size > 0:
                self.ax.scatter(big_oranges[:, 0], big_oranges[:, 1], c='darkorange', marker='s', s=100, label='Big Orange')

        # Plot origin and centers
        origin = self.pathGen.origin
        left_center = self.pathGen.leftCenter
        right_center = self.pathGen.rightCenter
        
        if origin is not None and not np.array_equal(origin, [0, 0]):
            self.ax.scatter(origin[0], origin[1], c='red', marker='x', s=100, label='Origin')
        if left_center is not None:
            self.ax.scatter(left_center[0], left_center[1], c='magenta', marker='x', s=100, label='Left Center')
        if right_center is not None:
            self.ax.scatter(right_center[0], right_center[1], c='cyan', marker='x', s=100, label='Right Center')

        # Plot car position
        car_x = self.state.pose.pose.position.x
        car_y = self.state.pose.pose.position.y
        self.ax.scatter(car_x, car_y, c='black', marker='o', s=100, label='Car')
        
        # Plot generated path
        if path is not None and len(path) > 0:
            self.ax.plot(path[:, 0], path[:, 1], 'g-', linewidth=2, label='Path')

        self.ax.set_title(f"Skidpad Planner - Phase Count: {self.pathGen.count}")
        self.ax.set_xlabel("X (m)")
        self.ax.set_ylabel("Y (m)")
        self.ax.axis('equal')
        self.ax.legend(loc='upper right', bbox_to_anchor=(1.15, 1))
        
        plt.pause(0.001)

    def _local_to_global(self, local_x: float, local_y: float) -> tuple:
        """
        Transform a single point from the car-relative Obj_F frame
        into the global map frame using the current odometry pose.

        CarMaker publishes cones in Obj_F, whose origin is at the front axle
        (Fr1A).  The odometry reference point is 1.532 m *behind* the front
        axle (towards the rear of the car).  We therefore shift local_x by
        +1.532 m before rotating, so the cone is expressed relative to the
        same origin that the odometry uses.

        Args:
            local_x: X position in Obj_F (metres ahead of front axle).
            local_y: Y position in Obj_F (metres to the left of front axle).

        Returns:
            (global_x, global_y) in the map frame.
        """
        # Offset from Obj_F (front-axle origin) to odometry reference centre
        OBJ_F_TO_ODOM_OFFSET_X = 1.532  # metres forward from odom origin to Fr1A

        pose = self.state.pose.pose
        car_x = pose.position.x
        car_y = pose.position.y
        q = pose.orientation
        _, _, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)

        # Shift cone into the odom-reference frame, then rotate + translate
        cx = local_x + OBJ_F_TO_ODOM_OFFSET_X
        cy = local_y
        global_x = (cx * cos_yaw) - (cy * sin_yaw) + car_x
        global_y = (cx * sin_yaw) + (cy * cos_yaw) + car_y
        return global_x, global_y

    def listenerCallback(self, poseArrayMsg: MarkerArray) -> None:
        """
        Callback function for handling MarkerArray messages.

        Cones arrive in the car-relative Obj_F frame from /carmaker/ObjectList.
        Each cone is transformed into the global map frame using the car's
        current odometry pose before being passed to the path planner.

        Args:
            poseArrayMsg (MarkerArray): The incoming MarkerArray message.

        Returns:
            None
        """
        # Extract cone positions, classifying each cone by color/size
        # instead of using the raw (unreliable) marker.type field.
        # FakeSLAM already publishes cones in the global "map" frame (same
        # frame as the odometry), so NO local->global transform is applied.
        new_cone_positions_list = []
        for lm in poseArrayMsg.landmarks:
            cone_type = LANDMARK_TO_CONE.get(lm.type, UNKNOWN)
            new_cone_positions_list.append([lm.position.x, lm.position.y, cone_type])

        new_cone_positions = np.array(new_cone_positions_list)

        if new_cone_positions.size == 0:
            return

        if not self._odom_received:
            return  # need the car pose from SLAM before planning

        # Visible-cone diagnostics: FakeSLAM only reveals cones within 4.5 m
        # (forward half-plane) and accumulates them as the car moves.
        cx = self.state.pose.pose.position.x
        cy = self.state.pose.pose.position.y
        dist = np.hypot(new_cone_positions[:, 0] - cx, new_cone_positions[:, 1] - cy)
        self.get_logger().info(
            f"FakeSLAM cones: {len(new_cone_positions)} known, "
            f"{int(np.sum(dist <= 4.5))} within 4.5 m, nearest {dist.min():.2f} m",
            throttle_duration_sec=1.0,
        )

        # [STRESS TEST] Optionally remove specific or all cones before planning
        filtered_cones = self._remove_all_cones(new_cone_positions)
        self.conePositions = self._remove_big_orange_cones(filtered_cones)

        # Generate the path
        self.finalPath.poses = []
        # self.timeStart = time.time()
        path = self.pathGen.getPath(self.state, self.conePositions)
        # self.timeStep = time.time() - self.timeStart
        # self.get_logger().info(f"path is {path} ")
        # self.get_logger().info(f"time_step is {self.timeStep} ")

        if path is None:
            return

        self.current_path_array = path

        # Convert the path to PoseStamped messages and publish it
        for i in path:
            pose = PoseStamped()
            pose.pose.position.x = float(i[0])
            pose.pose.position.y = float(i[1])
            self.finalPath.poses.append(pose)
        self.finalPath.header.frame_id = "map"
        self.pathPub.publish(self.finalPath)


def main() -> None:
    """
    Main function that initializes the program and executes the path generation.

    Args:
        args: Command-line arguments.

    Returns:
        None
    """
    # Initialize the ROS2 node
    rclpy.init()
    # Create the path generation node
    skidPad = SkidPadPathPlannerNode()
    # Spin in a separate thread
    # thread = threading.Thread(target=rclpy.spin, args=(SkidPad, ), daemon=True)
    # thread.start()
    # Spin the node
    rclpy.spin(skidPad)
    # Destroy the node
    skidPad.destroy_node()
    # Shutdown the ROS2 client library
    rclpy.shutdown()


if __name__ == "__main__":
    main()