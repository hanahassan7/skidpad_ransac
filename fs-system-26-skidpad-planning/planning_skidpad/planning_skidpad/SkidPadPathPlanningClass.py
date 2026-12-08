"""Module providing a function printing python version."""

from typing import Tuple
from typing import Dict
import math
import numpy as np
from nav_msgs.msg import Odometry
import matplotlib.pyplot as plt
from tf_transformations import euler_from_quaternion
import random
from collections import deque


class SendPath():
    """
    Class for generating a path for the skidpad.

    Attributes:
        state (Odometry): The current state of the vehicle.
        count (int): The number of orange nodes passed.
        pastPos (np.array): The previous position of the vehicle.
        origin (np.array): The origin of the path.
        threshold (float): The maximum distance between points to merge.
        flag (int): A flag to check if the origin has been set.
        radiusMean (float): The mean radius of the circles.
    """

    # =========================================================================
    # [STARTUP - Runs Once]
    # =========================================================================

    def __init__(self) -> None:
        self.state = Odometry()
        self.count = 0
        self.pastPos = np.zeros(2)
        self.origin = np.array([15, 0])
        self.threshold = 0.2
        self.radiusMean = 9.125
        self.rightCenter = np.array([15,-9.125])
        self.right_center_history = deque(maxlen=20)
        self.leftCenter = np.array([15,9.125])
        self.left_center_history = deque(maxlen=20)
        self.bigOrangeCones = np.empty((0, 3))
        self.pointDensity = 30
        self.i = 0
        self.exit_path = None
        self.exit_path_saved = False

    # =========================================================================
    # [EVERY SENSOR FRAME - Entry Point & Cone Pre-processing]
    # =========================================================================

    def getPath(self, state: Odometry, cones: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generates a path based on the given cones and current state.

        Args:
            state (Odometry): Current state.
            cones (np.ndarray): Array of cones.
             
        Returns:
            Tuple[np.ndarray, np.ndarray]:
              Generated path as a NumPy array and the merged cones array.
        """
        # Store the previous position if the current state is not None
        if self.state is not None:
            self.pastPos = np.array(
                [self.state.pose.pose.position.x, self.state.pose.pose.position.y]
            )
        self.state = state
        orientationQ = state.pose.pose.orientation
        orientationList = [orientationQ.x, orientationQ.y, orientationQ.z, orientationQ.w]
        (_, _, yaw) = euler_from_quaternion(orientationList)
        self.carDirection = yaw

        # initialize variables
        rightBlueCones = np.empty((0, 3))
        leftBlueCones = np.empty((0, 3))
        rightYellowCones = np.empty((0, 3))
        leftYellowCones = np.empty((0, 3))
        orangeCones = np.empty((0, 3))
        unknownCones = np.empty((0, 3))
        # Classify cones based on their position and color
        (
            rightBlueCones,
            leftBlueCones,
            rightYellowCones,
            leftYellowCones,
            orangeCones,
            self.bigOrangeCones,
            unknownCones,
        ) = self.conesClassification(cones)
        # Filter out the orange cones
        orangeCones = self.orangeFilter(np.concatenate((orangeCones, self.bigOrangeCones), axis=0))
        # Classify unknown cones — all 4 color arrays at once.
        # Centers are fitted using the same meanCircles/RANSAC logic as getCirclesCenters.
        # rightBlueCones, rightYellowCones, leftBlueCones, leftYellowCones = self.classifyPoints(
        #     rightBlueCones, rightYellowCones, leftBlueCones, leftYellowCones, unknownCones
        # )
        # # Generate the path
        path = self.path(leftBlueCones,leftYellowCones, rightYellowCones, rightBlueCones, orangeCones)

        return path

    def conesClassification(
        self, cones: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Classifies cones based on their position relative to the robot's pose.

        Returns:
            Tuple: A tuple containing the classified cones arrays in the following order:
            - rightBlueCones: Array of blue cones on the right side of the robot.
            - leftBlueCones: Array of blue cones on the left side of the robot.
            - rightYellowCones: Array of yellow cones on the right side of the robot.
            - leftYellowCones: Array of yellow cones on the left side of the robot.
            - orangeCones: Array of orange cones.
            - bigOrange: Array of large orange cones.
            - unknownCones: Array of unknown cones.
        """
        # filter_outliers cones based on position and color
        rightBlueCones = np.array(cones[cones[:, 2] == 0][cones[cones[:, 2] == 0][:, 1] < 0])
        leftBlueCones = np.array(cones[cones[:, 2] == 0][cones[cones[:, 2] == 0][:, 1] >= 0])
        rightYellowCones = np.array(cones[cones[:, 2] == 1][cones[cones[:, 2] == 1][:, 1] < 0])
        leftYellowCones = np.array(cones[cones[:, 2] == 1][cones[cones[:, 2] == 1][:, 1] >= 0])
        orangeCones = np.array(cones[cones[:, 2] == 2])
        bigOrange = np.array(cones[cones[:, 2] == 3])
        unknownCones = np.array(cones[cones[:, 2] == 4])

        # Sort cones based on distance from robot's pose
        rightBlueCones = rightBlueCones[
            np.argsort(
                (rightBlueCones[:, 0] - self.state.pose.pose.position.x) ** 2
                + (rightBlueCones[:, 1] - self.state.pose.pose.position.y) ** 2
            )
        ]
        leftBlueCones = leftBlueCones[
            np.argsort(
                (leftBlueCones[:, 0] - self.state.pose.pose.position.x) ** 2
                + (leftBlueCones[:, 1] - self.state.pose.pose.position.y) ** 2
            )
        ]
        rightYellowCones = rightYellowCones[
            np.argsort(
                (rightYellowCones[:, 0] - self.state.pose.pose.position.x) ** 2
                + (rightYellowCones[:, 1] - self.state.pose.pose.position.y) ** 2
            )
        ]
        leftYellowCones = leftYellowCones[
            np.argsort(
                (leftYellowCones[:, 0] - self.state.pose.pose.position.x) ** 2
                + (leftYellowCones[:, 1] - self.state.pose.pose.position.y) ** 2
            )
        ]
        orangeCones = orangeCones[
            np.argsort(
                (orangeCones[:, 0] - self.state.pose.pose.position.x) ** 2
                + (orangeCones[:, 1] - self.state.pose.pose.position.y) ** 2
            )
        ]
        bigOrange = bigOrange[
            np.argsort(
                (bigOrange[:, 0] - self.state.pose.pose.position.x) ** 2
                + (bigOrange[:, 1] - self.state.pose.pose.position.y) ** 2
            )
        ]
        unknownCones = unknownCones[
            np.argsort(
                (unknownCones[:, 0] - self.state.pose.pose.position.x) ** 2
                + (unknownCones[:, 1] - self.state.pose.pose.position.y) ** 2
            )
        ]

        return (
            rightBlueCones,
            leftBlueCones,
            rightYellowCones,
            leftYellowCones,
            orangeCones,
            bigOrange,
            unknownCones,
        )

    def orangeFilter(self, orangeCones: np.ndarray) -> np.ndarray:
        """
        Filters out the orange cones that are outside the track.

        Args:
            orangeCones (np.ndarray): Array of orange cones.

        Returns:
            np.ndarray: Filtered array of orange cones.
        """
        if len(orangeCones) == 0:
            return orangeCones
        
        # Keep cones whose Y-coordinate is between -1.7 and 1.7 (inclusive)
        return orangeCones[(orangeCones[:, 1] >= -1.7) & (orangeCones[:, 1] <= 1.7)]

    # =========================================================================
    # [MAIN STATE MACHINE & COORDINATOR]
    # =========================================================================

    def path(
        self,
        leftBlueCones: np.ndarray,
        leftYellowCones: np.ndarray,
        rightYellowCones: np.ndarray,
        rightBlueCones: np.ndarray,
        orangeCones: np.ndarray
    ) -> np.ndarray:
        """
        Generates a path based on the given cones and current state.

        Args:
            rightBlueCones (np.array): Right blue cones.
            leftBlueCones (np.array): Left blue cones.
            rightYellowCones (np.array): Right yellow cones.
            leftYellowCones (np.array): Left yellow cones.
            orangeCones (np.array): Orange cones.
            bigOrange (np.array): Big orange cones.
            unknownCones (np.array): Unknown cones.

        Returns:
            np.array: Generated path as a NumPy array.
        """
        # Initialize variables
        path = np.empty((0, 2))  # Initialize an empty NumPy array
        # Get the current position
        pos = np.array([self.state.pose.pose.position.x, self.state.pose.pose.position.y])
        # update the counter based on the current position
        self.getOrigin()
        self.counter(pos)
        self.getCirclesCenters(leftBlueCones,leftYellowCones,rightYellowCones,rightBlueCones)
        # Generate the path based on the current count
        if self.count < 1:
            path = self.linePath(orangeCones, pos)
            path = self.connect_paths(path, self.rightCirclePath(), pos)
        elif self.count < 2:
            path = self.rightCirclePath(pos)
            path = np.concatenate((path, self.rightCirclePath()), axis=0)
        elif self.count < 3:
            path = self.rightCirclePath(pos)
            path = np.concatenate((path, self.leftCirclePath()), axis=0)
        elif self.count < 4:
            path = self.leftCirclePath(pos)
            path = np.concatenate((path, self.leftCirclePath()), axis=0)
        elif self.count < 5:
            path = self.leftCirclePath(pos)
            if self.exit_path_saved or pos[0] > self.origin[0] - 8:
                self.exit_path_saved = True
                path = np.concatenate((path, self.createPathToTarget(pos, np.array([self.origin[0] + 20, self.origin[1]]))), axis=0)
        elif self.count >= 5:
            path = self.createPathToTarget(pos, np.array([self.origin[0] + 20, self.origin[1]]))
            
        return path

    # =========================================================================
    # [TRACK GEOMETRY & STATE ESTIMATION HELPERS]
    # =========================================================================

    def findOrangeNodes(self, orangeConesMap: np.ndarray) -> np.ndarray:
        """
        Finds orange nodes based on specific conditions from the given orange cones map.

        Args:
            orangeConesMap (numpy.ndarray): Array containing nodes information.

        Returns:
            numpy.ndarray: Array of orange nodes that satisfy the conditions.
        """
        # Initialize an empty array to store orange nodes
        orangeNodes = np.zeros((0, 3))

        for cone1 in orangeConesMap:
            lowestDist = float("inf")
            nearestCone = np.zeros((0,))

            # Find the nearest cone to the current cone
            for cone2 in orangeConesMap:
                if not np.array_equal(cone1, cone2) and cone1[1] * cone2[1] < 0:
                    dist = math.sqrt((cone1[0] - cone2[0]) ** 2 + (cone1[1] - cone2[1]) ** 2)
                    if dist < lowestDist:
                        lowestDist = dist
                        nearestCone = cone2
            # Calculate the average position between the current cone and the nearest cone
            if not np.array_equal(nearestCone, np.zeros((0,))):
                avgX = round((cone1[0] + nearestCone[0]) / 2, 2)
                avgY = round((cone1[1] + nearestCone[1]) / 2, 2)
                newNode = np.array([[avgX, avgY, cone1[2]]])

                # Add the new node to the orange nodes array if it does not already exist
                if not np.any(np.all(orangeNodes[:, :2] == newNode[:, :2], axis=1)):
                    orangeNodes = np.concatenate((orangeNodes, newNode), axis=0)
        return orangeNodes

    def getOrigin(self) -> None:
        """
        Gets the origin based on the given cones.

        Args:
            bigOrange (np.ndarray): Array of big orange cones.
            leftBlueCones (np.ndarray): Array of left blue cones.
            rightYellowCones (np.ndarray): Array of right yellow cones.

        Returns:
            None
        """
        if len(self.left_center_history) > 0 and len(self.right_center_history) > 0:
            self.origin = (self.leftCenter + self.rightCenter) / 2
        elif len(self.bigOrangeCones) == 4:
            # Assuming bigOrange contains the coordinates of the 4 orange cones
            x1, y1, _ = self.bigOrangeCones[0]
            x2, y2, _ = self.bigOrangeCones[1]
            x3, y3, _ = self.bigOrangeCones[2]
            x4, y4, _ = self.bigOrangeCones[3]

            # Calculate the distances between each pair of cones
            d1 = np.linalg.norm([x1 - x2, y1 - y2])
            d2 = np.linalg.norm([x1 - x3, y1 - y3])
            d3 = np.linalg.norm([x1 - x4, y1 - y4])
            d4 = np.linalg.norm([x2 - x3, y2 - y3])
            d5 = np.linalg.norm([x2 - x4, y2 - y4])
            d6 = np.linalg.norm([x3 - x4, y3 - y4])

            # Store distances alongside their coordinate pairs (x_start, y_start, x_end, y_end)
            distances = [
                (d1, (x1, y1, x2, y2)),
                (d2, (x1, y1, x3, y3)),
                (d3, (x1, y1, x4, y4)),
                (d4, (x2, y2, x3, y3)),
                (d5, (x2, y2, x4, y4)),
                (d6, (x3, y3, x4, y4))
            ]

            # Sort by distance descending, so the two longest lines (the diagonals) are first
            distances.sort(key=lambda item: item[0], reverse=True)
            diagonal1 = distances[0][1]
            diagonal2 = distances[1][1]

            # Calculate the midpoints of the diagonals
            mid_x1 = (diagonal1[0] + diagonal1[2]) / 2
            mid_y1 = (diagonal1[1] + diagonal1[3]) / 2
            mid_x2 = (diagonal2[0] + diagonal2[2]) / 2
            mid_y2 = (diagonal2[1] + diagonal2[3]) / 2

            # The center of the rectangle is the midpoint of the diagonals
            self.origin = np.array(
                [
                    (mid_x1 + mid_x2) / 2,
                    (mid_y1 + mid_y2) / 2,
                ]
            )
        elif len(self.right_center_history) > 0:
            self.origin = np.array([self.rightCenter[0] , self.rightCenter[1] + self.radiusMean])
        elif len(self.left_center_history) > 0:
            self.origin = np.array([self.leftCenter[0] , self.leftCenter[1] - self.radiusMean])
        else:
            self.origin = (self.leftCenter + self.rightCenter) / 2

    def counter(self, pos: np.ndarray) -> None:
        """
        Counts the number of orange nodes passed in and updates internal state.

        Args:
            pos (np.array): Current position [x, y].
            bigOrange (np.array): Array of big orange nodes.

        Returns:
            None
        """
        # Check if the robot has passed an orange node and update the counter and origin
        if np.array_equal(self.origin, np.array([0, 0])):
            return None

        # Define crossing zone tolerance
        y_tolerance = 2.0  # meters

        # Check if we're within the x-coordinate counting zone
        y_within_zone = abs(pos[1] - self.origin[1]) < y_tolerance

        # Detect crossing from either direction
        crossing_right = (pos[0] > self.origin[0]) and (self.pastPos[0] <= self.origin[0])

        # Make sure we're not too far from the origin in x-direction
        if y_within_zone and crossing_right:
            self.count += 1

        return None

    def getCirclesCenters(
        self,
        leftBlueCones: np.ndarray,
        leftYellowCones: np.ndarray,
        rightYellowCones: np.ndarray,
        rightBlueCones: np.ndarray
    ) -> None:
        # Compute potential new centers
        new_right_center = np.array([0, 0])
        new_left_center = np.array([0, 0])

        # Calculate right circle center
        if len(rightYellowCones) >= 2 and len(rightBlueCones) >= 2:
            new_right_center = self.meanCircles(rightYellowCones, rightBlueCones, self.rightCenter)
        elif len(rightYellowCones) >= 2:
            new_right_center = self.ransac_circle_with_estimate(points=rightYellowCones,
                                                            radius=self.radiusMean - 1.5,
                                                            estimated_center=self.rightCenter,
                                                            iterations=len(rightYellowCones))
        elif len(rightBlueCones) >= 2:
            new_right_center = self.ransac_circle_with_estimate(points=rightBlueCones,
                                                            radius=self.radiusMean + 1.5,
                                                            estimated_center=self.rightCenter,
                                                            iterations=len(rightBlueCones))
        # handle with big orange cones
        elif len(self.bigOrangeCones) > 2:
            rightOrangeCones = np.array(self.bigOrangeCones[self.bigOrangeCones[:, 1] < 0])
            if len(rightOrangeCones) == 2:
                new_right_center = self.ransac_circle_with_estimate(points=rightOrangeCones,
                                                            radius=self.radiusMean - 1.5,
                                                            estimated_center=self.rightCenter,
                                                            iterations=len(rightOrangeCones))

        # Calculate left circle center
        if len(leftBlueCones) >= 2 and len(leftYellowCones) >= 2:
            new_left_center = self.meanCircles(leftBlueCones, leftYellowCones, self.leftCenter)
        elif len(leftBlueCones) >= 2:
            new_left_center = self.ransac_circle_with_estimate(points=leftBlueCones,
                                                            radius=self.radiusMean - 1.5,
                                                            estimated_center=self.leftCenter,
                                                            iterations=len(leftBlueCones))
        elif len(leftYellowCones) >= 2:
            new_left_center = self.ransac_circle_with_estimate(points=leftYellowCones,
                                                            radius=self.radiusMean + 1.5,
                                                            estimated_center=self.leftCenter,
                                                            iterations=len(leftYellowCones))
        # handle with big orange cones
        elif len(self.bigOrangeCones) > 2:
            leftOrangeCones = np.array(self.bigOrangeCones[self.bigOrangeCones[:, 1] > 0])
            if len(leftOrangeCones) == 2:
                new_left_center = self.ransac_circle_with_estimate(points=leftOrangeCones,
                                                            radius=self.radiusMean - 1.5,
                                                            estimated_center=self.leftCenter,
                                                            iterations=len(leftOrangeCones))
        if new_right_center is not None:
            if np.linalg.norm(new_right_center - self.rightCenter) < 5.0:
                self.right_center_history.append(new_right_center)
                smoothedRightCenter = self.get_smoothed_center(self.right_center_history)
                if smoothedRightCenter is not None:
                    self.rightCenter = smoothedRightCenter

        if new_left_center is not None:
            if np.linalg.norm(new_left_center - self.leftCenter) < 5.0:
                self.left_center_history.append(new_left_center)
                smoothedLeftCenter = self.get_smoothed_center(self.left_center_history)
                if smoothedLeftCenter is not None:
                    self.leftCenter = smoothedLeftCenter

    def meanCircles(self, innerBoundaryCones: np.ndarray, outerBoundaryCones: np.ndarray, estimatedCenter: np.ndarray) -> np.ndarray:
        """
        Estimates the circle center by fitting RANSAC circles to both the inner and outer boundary cones.
        The result is the average of both estimates, providing a more robust center estimate.

        Args:
            innerBoundaryCones (np.ndarray): Cones on the inner track boundary (closer to circle center).
                                             For the right circle: yellow cones.
                                             For the left circle: blue cones.
            outerBoundaryCones (np.ndarray): Cones on the outer track boundary (farther from circle center).
                                             For the right circle: blue cones.
                                             For the left circle: yellow cones.
            estimatedCenter (np.ndarray): Prior estimate of the circle center used to disambiguate RANSAC solutions.

        Returns:
            np.ndarray: Best estimate of the circle center [x, y].
        """
        # Fit circles to the given cones
        bestCenter1 = self.ransac_circle_with_estimate(points=innerBoundaryCones,
                                                            radius=self.radiusMean - 1.5,
                                                            estimated_center=estimatedCenter,
                                                            iterations=len(innerBoundaryCones))
        bestCenter2 = self.ransac_circle_with_estimate(points=outerBoundaryCones,
                                                            radius=self.radiusMean + 1.5,
                                                            estimated_center=estimatedCenter,
                                                            iterations=len(outerBoundaryCones))

        # Calculate the mean of the circle
        if bestCenter1 is not None and bestCenter2 is not None:
            bestCenter = (bestCenter1 + bestCenter2)/2
        elif bestCenter2 is not None:
            bestCenter = bestCenter2
        elif bestCenter1 is not None:
            bestCenter = bestCenter1
        else:
            bestCenter = estimatedCenter
        return bestCenter

    def ransac_circle_with_estimate(self, points: np.ndarray, radius: float, estimated_center: np.ndarray, threshold=0.5, iterations=10):
        best_center = None
        best_inliers = 0
        
        if len(points) < 2:
            return estimated_center
            
        for _ in range(iterations):
            indices = np.random.choice(len(points), 2, replace=False)
            p1, p2 = points[indices]
            
            center = self.find_circle_center_from_estimate(p1, p2, radius, estimated_center)
            if center is None:
                continue

            # Vectorized distance calculation across all points
            dists = np.linalg.norm(points[:, :2] - center, axis=1)
            inliers = np.sum(np.abs(dists - radius) <= threshold)
            
            if inliers > best_inliers:
                best_inliers = inliers
                best_center = center
        
        return best_center

    def find_circle_center_from_estimate(self, p1, p2, radius, estimated_center):
        """Return the candidate center closer to the estimated one."""
        p1 = p1[:2]
        p2 = p2[:2]
        estimated_center = estimated_center[:2]

        mid = (p1 + p2) / 2
        d = np.linalg.norm(p1 - p2)
        
        if d == 0 or d > 2 * radius:
            return None  # No valid circle or identical points
        
        h = np.sqrt(max(0, radius**2 - (d/2)**2))
        perp = np.array([-(p2 - p1)[1], (p2 - p1)[0]]) / d  # Normalized perpendicular vector

        center1 = mid + h * perp
        center2 = mid - h * perp

        # Return the one closer to the estimated center
        dist1 = np.linalg.norm(center1 - estimated_center)
        dist2 = np.linalg.norm(center2 - estimated_center)
        return center1 if dist1 < dist2 else center2

    def get_smoothed_center(self, center_history: list) -> np.ndarray:
        """
        Calculates the smoothed center point by averaging a history of center coordinates.

        Args:
            center_history (list): A list of recent center coordinate arrays [x, y].

        Returns:
            np.ndarray: The geometric mean of the centers as an [x, y] array, or None if history is empty.
        """
        if len(center_history) == 0:
            return None

        points = np.array(center_history)
        mean = np.mean(points, axis=0)
        return mean

    # =========================================================================
    # [BRANCHES BY self.count - PATH GENERATION & GEOMETRIC HELPERS]
    # =========================================================================

    def linePath(self, orangeNodes: np.ndarray, pos: np.ndarray) -> np.ndarray:
        """
        Generates a line path based on orange nodes and a given position.

        Args:
            orangeNodes (np.ndarray): Array of orange nodes.
            pos (list): Current position.

        Returns:
            np.ndarray: Array representing the line path.
        """
        if orangeNodes.shape[0] < 2:
            direction = self.origin - np.array([0,0])
            return self.createStraightPath(pos, math.atan2(direction[1], direction[0]), self.pointDensity)

        path = np.zeros((0, 2))

        # filter_outliers orange nodes based on position
        # retain orangeNodes where Y > pos.Y (intentional check parameter on Y-axis)
        orangeNodes = orangeNodes[orangeNodes[:, 1] >= pos[1]]

        # Check if there are no orange nodes
        if orangeNodes.shape[0] < 2:
            direction = self.origin - np.array([0,0])
            return self.createStraightPath(pos, math.atan2(direction[1], direction[0]), self.pointDensity)

        # Initialize variables for line fitting using the FILTERED nodes
        if self.origin[0] != 0:
            x = np.append(orangeNodes[:, 0], self.origin[0])
            y = np.append(orangeNodes[:, 1], self.origin[1])
        else:
            x = orangeNodes[:, 0]
            y = orangeNodes[:, 1]

        # Generate the path
        try:
            matrix = np.c_[x, np.ones_like(x)]
            slope, const = np.linalg.solve(matrix.T @ matrix, matrix.T @ y)
        except np.linalg.LinAlgError:
            slope = 0
            const = 0

        # Find the end point of the path
        if self.count < 4 and not np.array_equal(self.origin, [0, 0]):
            x = np.linspace(
                float(pos[0]), self.origin[0], int(abs(pos[0] - self.origin[0]) + 1) * self.pointDensity
            )
        elif self.count < 4:
            x = np.linspace(
                float(pos[0]), float(pos[0]) + 5, int(abs(pos[0] - (float(pos[0]) + 5)) + 1) * self.pointDensity
            )

        if round(slope, 1) != 0.0:
            path = np.column_stack((x, slope * x + const))
        else:
            path = np.column_stack((x,np.full_like(x, pos[1])))

        return path

    def createStraightPath(self, startPoint: np.ndarray, direction: float, numPoints: int) -> np.ndarray:
        """
        Creates a list of points along a straight path with a given distance between points.

        Args:
            start_point: A tuple (x, y) representing the starting point.
            direction: Direction in radians.
            num_points: Total number of points in the path (including the starting point).

        Returns:
            A list of tuples (x, y) representing the points on the path.
        """
        # Calculate step vector components
        deltaX = math.cos(direction)
        deltaY = math.sin(direction)

        # Generate all points at once (vectorized, no loop)
        steps = np.arange(numPoints)
        path = startPoint[:2] + np.column_stack((steps * deltaX, steps * deltaY))

        return path

    def rightCirclePath(
        self, pos: np.ndarray = np.array([0, 0])
    ) -> np.ndarray:
        """
        Generates a circular path based inner cones.

        Args:
            innerCones (np.ndarray): Array of inner cones.
            pos (np.ndarray, optional): Position array. Defaults to np.array([0, 0]).

        Returns:
            np.ndarray: Circular path represented by an array of points.
        """
        if np.array_equal(pos, np.array([0, 0])):
            pos = np.array([self.rightCenter[0], self.rightCenter[1] + self.radiusMean])

        # Calculate the start angle using atan2 (handles all quadrants correctly)
        start = math.atan2(pos[1] - self.rightCenter[1], pos[0] - self.rightCenter[0])
        
        # Fix atan2 wrapping when approaching the end of the right circle (last quadrant)
        if start > math.pi / 2:
            start -= 2 * math.pi

        # Generate the arc from start to -3π/2 (counterclockwise, full right circle)
        num_points = int(abs(start - (-3 * math.pi / 2)) + 1) * self.pointDensity
        seta = np.linspace(start, -3 * math.pi / 2, num_points)

        # Parametric form: x = r*cos(θ) + cx,  y = r*sin(θ) + cy
        # sin(θ) naturally gives correct sign for upper/lower halves — no sqrt needed
        x = self.radiusMean * np.cos(seta) + self.rightCenter[0]
        y = self.radiusMean * np.sin(seta) + self.rightCenter[1]
        return np.column_stack((x, y))

    def dist(self, seta1: float, seta2: float) -> float:
        """
        Calculates the distance between two angles.

        Args:
            seta1 (float): First angle.
            seta2 (float): Second angle.

        Returns:
            float: Distance between the two angles.
        """
        return abs(seta1 - seta2)

    def connect_paths(self, path1, path2, car_pos, max_gap=1.0):
        """
        Connects two paths by adding intermediate points if the gap is too large.
        
        Args:
            path1: First path (numpy array of points)
            path2: Second path (numpy array of points)
            max_gap: Maximum allowed distance between consecutive points
            
        Returns:
            Connected path as numpy array
        """
        if len(path2) == 0:
            return np.concatenate((path1, path2), axis=0)
        # Get last point of first path and first point of second path
        elif len(path1) == 0:
            last_point = car_pos
        else:
            last_point = path1[-1]
        first_point = path2[0]
        
        # Calculate distance between paths
        distance = np.linalg.norm(last_point - first_point)
        
        if distance > max_gap:
            # Calculate number of points needed
            num_points = int(np.ceil(distance / max_gap)) - 1
            
            # Create intermediate points
            t = np.linspace(0, 1, num_points + 2)[1:-1, np.newaxis]
            interpolated_points = last_point * (1 - t) + first_point * t
            # Concatenate all paths
            return np.concatenate((path1, interpolated_points, path2), axis=0)
        else:
            return np.concatenate((path1, path2), axis=0)

    def leftCirclePath(
        self, pos: np.ndarray = np.array([0, 0])
    ) -> np.ndarray:
        """
        Generates a circular path based inner cones.

        Args:
            innerCones (np.ndarray): Array of inner cones.
            pos (np.ndarray, optional): Position array. Defaults to np.array([0, 0]).

        Returns:
            np.ndarray: Circular path represented by an array of points.
        """
        if np.array_equal(pos, np.array([0, 0])):
            pos = np.array([self.leftCenter[0], self.leftCenter[1] - self.radiusMean])

        # Calculate the start angle using atan2 (handles all quadrants correctly)
        start = math.atan2(pos[1] - self.leftCenter[1], pos[0] - self.leftCenter[0])
        
        # Fix atan2 wrapping when approaching the end of the left circle (last quadrant)
        if start < -math.pi / 2:
            start += 2 * math.pi

        # Generate the arc from start to +3π/2 (clockwise, full left circle)
        num_points = int(abs(start - (3 * math.pi / 2)) + 1) * self.pointDensity
        seta = np.linspace(start, 3 * math.pi / 2, num_points)

        # Parametric form: x = r*cos(θ) + cx,  y = r*sin(θ) + cy
        # sin(θ) naturally gives correct sign for upper/lower halves — no sqrt needed
        x = self.radiusMean * np.cos(seta) + self.leftCenter[0]
        y = self.radiusMean * np.sin(seta) + self.leftCenter[1]
        return np.column_stack((x, y))

    def createPathToTarget(self, startPoint: np.ndarray, target: np.ndarray, stepSize: float = 0.05) -> np.ndarray:
        """
        Creates a straight path from startPoint to target.

        Args:
            startPoint: (x, y) starting coordinate.
            target:     (x, y) target coordinate.
            stepSize:   Distance between consecutive points (metres). Default: 1.0.

        Returns:
            np.ndarray of shape (numPoints, 2) ending exactly at target.
        """
        # Guard: start and target are the same point
        if np.allclose(startPoint[:2], target[:2]):
            return startPoint[:2].reshape(1, 2)

        direction = math.atan2(target[1] - startPoint[1], target[0] - startPoint[0])
        distance = np.linalg.norm(target[:2] - startPoint[:2])
        numPoints = max(2, int(distance / stepSize) + 1)

        path = self.createStraightPath(startPoint, direction, numPoints)
        path[-1] = target[:2]  # Clamp last point exactly to target
        return path

    # =========================================================================
    # [INACTIVE / OPTIONAL HELPER - Commented out in getPath()]
    # =========================================================================

    def classifyPoints(
        self,
        rightBlueCones: np.ndarray,
        rightYellowCones: np.ndarray,
        leftBlueCones: np.ndarray,
        leftYellowCones: np.ndarray,
        unknownPoints: np.ndarray,
    ) -> tuple:
        """
        Classifies unknown cones using the already-fitted circle centers from class state.

        Uses self.rightCenter and self.leftCenter (fitted and smoothed by getCirclesCenters
        in the current timestep) to avoid redundant RANSAC refitting. For each unknown cone:
          1. Computes residual error against both stored circle centers.
          2. Assigns the cone to the circle with the lower residual (if within threshold).
          3. Within that circle, determines color from boundary distance:
             - Right circle: dist < radiusMean → inner → Yellow; else → outer → Blue
             - Left circle:  dist < radiusMean → inner → Blue;   else → outer → Yellow

        Args:
            rightBlueCones (np.ndarray):   Outer boundary cones of the right circle.
            rightYellowCones (np.ndarray): Inner boundary cones of the right circle.
            leftBlueCones (np.ndarray):    Inner boundary cones of the left circle.
            leftYellowCones (np.ndarray):  Outer boundary cones of the left circle.
            unknownPoints (np.ndarray):    Cones with unknown color to be classified.

        Returns:
            tuple: (rightBlueCones, rightYellowCones, leftBlueCones, leftYellowCones)
        """
        if len(unknownPoints) == 0:
            return rightBlueCones, rightYellowCones, leftBlueCones, leftYellowCones

        pts = unknownPoints[:, :2]

        # ── Center resolution ─────────────────────────────────────────────────────
        # Primary: use already-smoothed state centers (no refitting cost).
        # Fallback: if a circle has ZERO colored cones on both boundaries,
        #   split unknown cones by y-sign (right: y < 0, left: y > 0) and fit a
        #   temporary RANSAC circle from those unknowns for this frame only.
        right_center = self.rightCenter
        left_center  = self.leftCenter

        right_has_colored = len(rightYellowCones) > 0 or len(rightBlueCones) > 0
        left_has_colored  = len(leftYellowCones)  > 0 or len(leftBlueCones)  > 0

        if not right_has_colored:
            # Filter unknowns spatially: right circle is on the y < 0 side
            right_unknown_candidates = unknownPoints[unknownPoints[:, 1] < 0]
            if len(right_unknown_candidates) >= 2:
                right_center = self.ransac_circle_with_estimate(
                    points=right_unknown_candidates,
                    radius=self.radiusMean,
                    estimated_center=self.rightCenter,
                    iterations=len(right_unknown_candidates),
                )

        if not left_has_colored:
            # Filter unknowns spatially: left circle is on the y > 0 side
            left_unknown_candidates = unknownPoints[unknownPoints[:, 1] > 0]
            if len(left_unknown_candidates) >= 2:
                left_center = self.ransac_circle_with_estimate(
                    points=left_unknown_candidates,
                    radius=self.radiusMean,
                    estimated_center=self.leftCenter,
                    iterations=len(left_unknown_candidates),
                )

        # If both centers are still unresolvable, nothing can be classified.
        if right_center is None and left_center is None:
            return rightBlueCones, rightYellowCones, leftBlueCones, leftYellowCones

        INF = np.full(len(unknownPoints), np.inf)
        right_err = (np.abs(np.linalg.norm(pts - right_center, axis=1) - self.radiusMean)
                     if right_center is not None else INF)
        left_err  = (np.abs(np.linalg.norm(pts - left_center,  axis=1) - self.radiusMean)
                     if left_center  is not None else INF)

        best_err     = np.minimum(right_err, left_err)
        in_threshold = best_err <= self.threshold

        goes_right = in_threshold & (right_err <= left_err)
        goes_left  = in_threshold & (left_err  <  right_err)

        # --- Right circle: dist < radiusMean → inner → Yellow, else outer → Blue ---
        if np.any(goes_right):
            right_pts  = unknownPoints[goes_right]
            right_dist = np.linalg.norm(right_pts[:, :2] - right_center, axis=1)
            is_inner_r = right_dist < self.radiusMean

            new_yellow_r = right_pts[is_inner_r]
            new_blue_r   = right_pts[~is_inner_r]

            if len(new_yellow_r) > 0 and len(rightYellowCones) > 0:
                new_yellow_r = new_yellow_r.copy()
                new_yellow_r[:, 2] = rightYellowCones[0, 2]
                rightYellowCones = np.vstack((rightYellowCones, new_yellow_r))
            if len(new_blue_r) > 0 and len(rightBlueCones) > 0:
                new_blue_r = new_blue_r.copy()
                new_blue_r[:, 2] = rightBlueCones[0, 2]
                rightBlueCones   = np.vstack((rightBlueCones, new_blue_r))

        # --- Left circle: dist < radiusMean → inner → Blue, else outer → Yellow ---
        if np.any(goes_left):
            left_pts  = unknownPoints[goes_left]
            left_dist = np.linalg.norm(left_pts[:, :2] - left_center, axis=1)
            is_inner_l = left_dist < self.radiusMean

            new_blue_l   = left_pts[is_inner_l]
            new_yellow_l = left_pts[~is_inner_l]

            if len(new_blue_l) > 0 and len(leftBlueCones) > 0:
                new_blue_l = new_blue_l.copy()
                new_blue_l[:, 2] = leftBlueCones[0, 2]
                leftBlueCones  = np.vstack((leftBlueCones, new_blue_l))
            if len(new_yellow_l) > 0 and len(leftYellowCones) > 0:
                new_yellow_l = new_yellow_l.copy()
                new_yellow_l[:, 2] = leftYellowCones[0, 2]
                leftYellowCones = np.vstack((leftYellowCones, new_yellow_l))

        return rightBlueCones, rightYellowCones, leftBlueCones, leftYellowCones
