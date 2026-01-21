import torch
import numpy as np
import pybullet as p
import time
import imageio
from sim.environment import Environment
from models.policy import PolicyNet

# -------------------------------
# CONFIG
# -------------------------------
STATE_DIM = 5        # x, y, yaw, dx, dy
ACTION_DIM = 2       # linear_vel, angular_vel
MODEL_PATH = "models/policy.pt"
NUM_EPISODES = 1
MAX_STEPS = 200
GIF_PATH = "demo.gif"
FRAME_SKIP = 2
SLEEP_TIME = 0.01

# -------------------------------
# HELPER: Capture Frame
# -------------------------------
def capture_frame(env):
    # Get robot position
    robot_pos, _ = p.getBasePositionAndOrientation(env.robot_id)

    # Camera follows robot
    p.resetDebugVisualizerCamera(
        cameraDistance=4,
        cameraYaw=45,
        cameraPitch=-30,
        cameraTargetPosition=robot_pos
    )

    # Capture RGB image
    width, height, rgbImg, _, _ = p.getCameraImage(
        width=320,
        height=320,
        renderer=p.ER_BULLET_HARDWARE_OPENGL
    )

    rgb_array = np.array(rgbImg, dtype=np.uint8)

    # Handle 1D array returned by PyBullet
    if rgb_array.ndim == 1 and rgb_array.size == width * height * 4:
        rgb_array = rgb_array.reshape((height, width, 4))

    # If still 2D, expand to 3 channels
    if rgb_array.ndim == 2:
        rgb_array = np.stack([rgb_array]*3, axis=2)

    # Keep only RGB channels
    if rgb_array.shape[2] == 4:
        rgb_array = rgb_array[:, :, :3]

    # Flip vertically for correct orientation
    rgb_array = np.flip(rgb_array, axis=0)

    return rgb_array

# -------------------------------
# LOAD LEARNED POLICY
# -------------------------------
device = torch.device("cpu")
policy = PolicyNet(STATE_DIM, ACTION_DIM).to(device)
policy.load_state_dict(torch.load(MODEL_PATH, map_location=device))
policy.eval()

# -------------------------------
# MAIN DEMO
# -------------------------------
frames = []
env = Environment(gui=True)

for episode in range(NUM_EPISODES):
    env.reset()
    for step in range(MAX_STEPS):
        # Get state
        state = env.get_state()
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)

        # Get action from learned policy
        with torch.no_grad():
            action = policy(state_tensor).squeeze(0).numpy()

        # Step simulation
        env.step(action)

        # Capture frame for GIF
        if step % FRAME_SKIP == 0:
            frames.append(capture_frame(env))

        # Stop if goal reached
        if env.is_done():
            break

# -------------------------------
# SAVE GIF
# -------------------------------
if frames:
    print(f"Saving demo GIF to {GIF_PATH} ...")
    imageio.mimsave(GIF_PATH, frames, fps=20)
    print("Done! GIF saved.")
else:
    print("No frames captured! Check GUI settings.")

# Close PyBullet
env.close()
