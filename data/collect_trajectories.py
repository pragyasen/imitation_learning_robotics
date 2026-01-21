import numpy as np
from sim.environment import Environment
from sim.expert_controller import expert_policy
import pybullet as p

states, actions = [], []

env = Environment(gui=False)

for episode in range(200):
    for step in range(200):
        state = env.get_state()
        action = expert_policy(state)

        states.append(state)
        actions.append(action)

        p.resetBaseVelocity(
            env.robot_id,
            linearVelocity=[action[0], 0, 0],
            angularVelocity=[0, 0, action[1]]
        )
        p.stepSimulation()

np.savez("data/trajectories.npz",
         states=np.array(states),
         actions=np.array(actions))
