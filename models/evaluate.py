import torch
import numpy as np
import pybullet as p
import time
from sim.environment import Environment
from sim.expert_controller import expert_policy
from models.policy import PolicyNet

# -------------------------------
# CONFIG
# -------------------------------
STATE_DIM = 5        # x, y, yaw, dx to goal, dy to goal
ACTION_DIM = 2       # linear_vel, angular_vel
MODEL_PATH = "models/policy.pt"
NUM_EPISODES = 5
MAX_STEPS = 200
GUI = True           # Set False for faster headless runs
SLEEP_TIME = 0.01    # For visualization

# -------------------------------
# LOAD LEARNED POLICY
# -------------------------------
device = torch.device("cpu")
policy = PolicyNet(STATE_DIM, ACTION_DIM).to(device)
policy.load_state_dict(torch.load(MODEL_PATH, map_location=device))
policy.eval()

# -------------------------------
# EVALUATION LOOP
# -------------------------------
def run_episode(env, policy_fn=None, gui=True):
    """
    Run one episode.
    If policy_fn is None, uses expert controller.
    Returns: success (bool), steps taken
    """
    for step in range(MAX_STEPS):
        state = env.get_state()

        if policy_fn is None:
            # Expert
            action = expert_policy(state)
        else:
            # Learned policy
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                action = policy_fn(state_tensor).squeeze(0).numpy()

        # Apply action
        p.resetBaseVelocity(
            env.robot_id,
            linearVelocity=[action[0], 0, 0],
            angularVelocity=[0, 0, action[1]]
        )

        p.stepSimulation()
        if gui:
            time.sleep(SLEEP_TIME)

        # Check if robot reached goal
        pos, _ = p.getBasePositionAndOrientation(env.robot_id)
        dist_to_goal = np.linalg.norm(np.array(pos[:2]) - env.goal)
        if dist_to_goal < 0.2:
            return True, step+1  # success

    return False, MAX_STEPS  # failed

# -------------------------------
# MAIN EVALUATION
# -------------------------------
if __name__ == "__main__":
    env = Environment(gui=GUI)

    expert_successes = []
    learned_successes = []

    print("Evaluating expert controller...")
    for _ in range(NUM_EPISODES):
        success, steps = run_episode(env, policy_fn=None, gui=GUI)
        expert_successes.append((success, steps))

    print("Evaluating learned policy...")
    for _ in range(NUM_EPISODES):
        success, steps = run_episode(env, policy_fn=policy, gui=GUI)
        learned_successes.append((success, steps))

    # -------------------------------
    # RESULTS
    # -------------------------------
    def summarize(results):
        successes = [s for s, _ in results]
        steps = [st for _, st in results]
        return {
            "Success Rate": f"{np.mean(successes)*100:.1f}%",
            "Avg Steps": f"{np.mean(steps):.1f}"
        }

    print("\nExpert Policy Results:", summarize(expert_successes))
    print("Learned Policy Results:", summarize(learned_successes))
