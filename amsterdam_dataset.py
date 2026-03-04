import torch
import numpy as np
from torch.utils.data import Dataset


### Klassen läser in data från en .npz-fil och gör den tillgänglig som ett PyTorch Dataset.
class AmsterdamDataset(Dataset):
    def __init__(self, npz_path):
        data = np.load(npz_path)
        # Vi plattar ut sekvenserna till enskilda par: (Frame_t, Action_t) -> Frame_t+1
        self.frames = data['frames']   # [N, T, 128, 128, 3]
        self.actions = data['actions'] # [N, T, 2]
        self.n, self.t, _, _, _ = self.frames.shape

    def __len__(self):
        return self.n * (self.t - 1)

    def __getitem__(self, idx):
        seq_idx = idx // (self.t - 1)
        step_idx = idx % (self.t - 1)

        # Normalisera pixlar till [0, 1] och ändra till (C, H, W)
        curr_f = torch.from_numpy(self.frames[seq_idx, step_idx]).permute(2, 0, 1).float() / 255.0
        next_f = torch.from_numpy(self.frames[seq_idx, step_idx + 1]).permute(2, 0, 1).float() / 255.0
        action = torch.from_numpy(self.actions[seq_idx, step_idx]).float()

        return curr_f, action, next_f
