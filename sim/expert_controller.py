import numpy as np

def expert_policy(state):
    _, _, yaw, dx, dy = state
    angle_to_goal = np.arctan2(dy, dx)
    angle_error = angle_to_goal - yaw

    linear_vel = 1.0
    angular_vel = 2.0 * angle_error

    return np.array([linear_vel, angular_vel])
