import pybullet as p
import pybullet_data
import numpy as np
import time

class Environment:
    def __init__(self, gui=True):
        """
        Initialize the PyBullet environment.
        gui: True -> opens PyBullet GUI, False -> headless DIRECT mode
        """
        self.gui = gui
        if gui:
            # Force OpenGL2 for Windows to avoid GUI not showing
            self.client = p.connect(p.GUI, options="--opengl2")
        else:
            self.client = p.connect(p.DIRECT)

        # Standard setup
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8)

        # Load plane
        self.plane_id = p.loadURDF("plane.urdf")

        # Load robot (R2D2)
        self.robot_start_pos = [0, 0, 0.1]
        self.robot_start_orientation = p.getQuaternionFromEuler([0, 0, 0])
        self.robot_id = p.loadURDF("r2d2.urdf",
                                   self.robot_start_pos,
                                   self.robot_start_orientation)

        # Set goal position
        self.goal = np.array([5.0, 5.0])  # x, y

        # Optional: reset camera
        if gui:
            p.resetDebugVisualizerCamera(
                cameraDistance=6,
                cameraYaw=45,
                cameraPitch=-30,
                cameraTargetPosition=self.robot_start_pos
            )

        # Step simulation once to settle everything
        p.stepSimulation()
        if gui:
            time.sleep(0.1)

    def reset(self):
        """
        Reset robot to start position
        """
        p.resetBasePositionAndOrientation(
            self.robot_id,
            self.robot_start_pos,
            self.robot_start_orientation
        )
        p.resetBaseVelocity(self.robot_id, [0, 0, 0], [0, 0, 0])
        if self.gui:
            time.sleep(0.1)

    def get_state(self):
        """
        Return robot state for ML input:
        [x, y, yaw, dx_to_goal, dy_to_goal]
        """
        pos, orn = p.getBasePositionAndOrientation(self.robot_id)
        x, y = pos[0], pos[1]
        yaw = p.getEulerFromQuaternion(orn)[2]

        dx = self.goal[0] - x
        dy = self.goal[1] - y

        return np.array([x, y, yaw, dx, dy], dtype=np.float32)

    def step(self, action):
        """
        Apply velocity command to robot
        action: [linear_vel, angular_vel]
        """
        linear_vel, angular_vel = action
        p.resetBaseVelocity(
            self.robot_id,
            linearVelocity=[linear_vel, 0, 0],
            angularVelocity=[0, 0, angular_vel]
        )
        p.stepSimulation()
        if self.gui:
            time.sleep(0.01)

    def is_done(self, threshold=0.2):
        """
        Check if robot has reached the goal
        """
        pos, _ = p.getBasePositionAndOrientation(self.robot_id)
        dist = np.linalg.norm(np.array(pos[:2]) - self.goal)
        return dist < threshold

    def close(self):
        """
        Disconnect from PyBullet
        """
        p.disconnect(self.client)
