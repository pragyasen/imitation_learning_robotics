# Imitation Learning Simulation
Demonstrate imitation learning (behavioral cloning) for a mobile robot in simulation. A robot learns to navigate to a goal by mimicking expert demonstrations collected in a PyBullet environment.
The project is intentionally kept simple and modular to reflect how real-world robotics + ML codebases are structured.

## Concepts Covered
1. Imitation Learning / Behavioral Cloning
2. Supervised learning for control
3. Continuous action spaces
4. Physics-based simulation (PyBullet)
5. Robot state representations

## Steps
1. Design an expert controller that knows how to reach a goal
2. Collect trajectories of state–action pairs from the expert
3. Train a neural network policy using supervised learning
4. Deploy the learned policy back in simulation and visualize behavior <br>

This approach is known as Behavioral Cloning, a core form of imitation learning.
