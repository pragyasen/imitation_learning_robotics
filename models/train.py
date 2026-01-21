import torch
import numpy as np
from policy import PolicyNet

data = np.load("data/trajectories.npz")
states = torch.tensor(data["states"], dtype=torch.float32)
actions = torch.tensor(data["actions"], dtype=torch.float32)

model = PolicyNet(states.shape[1], actions.shape[1])
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = torch.nn.MSELoss()

for epoch in range(50):
    preds = model(states)
    loss = loss_fn(preds, actions)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

torch.save(model.state_dict(), "models/policy.pt")
