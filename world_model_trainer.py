import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np

from world_model_poc import WorldModelPoC
from amsterdam_dataset import AmsterdamDataset

### Denna fil innehåller träningsloopen för vår World Model. 
### Vi laddar in modellen och tränar på vårt dataset. Var 10:e epok sparas modellen ner.

# Träningsinställningar
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = WorldModelPoC().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.MSELoss()

dataset = AmsterdamDataset("resources/amsterdam_sequences_road_following.npz")
loader = DataLoader(dataset, batch_size=32, shuffle=True)

model_base_name = "resources/world_model"

LOAD_EXISTING_MODEL = True
if LOAD_EXISTING_MODEL:
    model = WorldModelPoC().to(device)
    model.load_state_dict(torch.load("resources/world_model_fine_tuned_30.pth"))

FINE_TUNE = True
if FINE_TUNE:
    # 2. Sänk Learning Rate för finjustering
    optimizer = optim.Adam(model.parameters(), lr=1e-5) 
    criterion = nn.MSELoss()

# En enkel loop
for epoch in range(50):
    for curr_f, action, next_f in loader:
        curr_f, action, next_f = curr_f.to(device), action.to(device), next_f.to(device)
        
        optimizer.zero_grad()
        pred_next = model(curr_f, action)
        loss = criterion(pred_next, next_f)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch}, Loss: {loss.item():.6f}")

    # Spara var 10:e epok
    if epoch % 10 == 0:
        torch.save(model.state_dict(), f"{model_base_name}_{epoch}.pth")

# Spara hela modellen (vikterna)
torch.save(model.state_dict(), f"{model_base_name}_final.pth")
print(f"Modellen sparad som {model_base_name}_final.pth")