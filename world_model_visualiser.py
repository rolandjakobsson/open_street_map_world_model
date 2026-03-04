import matplotlib.pyplot as plt
import torch
import numpy as np
from matplotlib.widgets import Button

from world_model_poc import WorldModelPoC
from amsterdam_dataset import AmsterdamDataset

### Denna fil visualiserar enskilda samples från vårt dataset, 
### där vi visar den nuvarande bilden (frame t), nästa bild (frame t+1) 
### OCH modellens prediktion för nästa bild (frame t+1).

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = WorldModelPoC().to(device)
model.load_state_dict(torch.load("resources/world_model_fine_tuned_20.pth", map_location=device))
model.eval()

dataset = AmsterdamDataset("resources/amsterdam_sequences.npz")

def run_visualiser(model, dataset, device):
    state = {"idx": np.random.randint(len(dataset))}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.subplots_adjust(bottom=0.18)

    ax_btn = fig.add_axes([0.44, 0.03, 0.13, 0.08])
    btn = Button(ax_btn, "Next  →\n(or press N)")

    ims = [ax.imshow(np.zeros((128, 128, 3))) for ax in axes]
    for ax in axes:
        ax.axis('off')

    def show_sample(idx):
        curr_f, action, next_f = dataset[idx]

        curr_f_batch = curr_f.unsqueeze(0).to(device)
        action_batch = action.unsqueeze(0).to(device)

        with torch.no_grad():
            pred_next = model(curr_f_batch, action_batch)

        ims[0].set_data(curr_f.permute(1, 2, 0).cpu().numpy())
        ims[1].set_data(next_f.permute(1, 2, 0).cpu().numpy())
        ims[2].set_data(pred_next.squeeze(0).permute(1, 2, 0).cpu().numpy())

        axes[0].set_title("Current Frame (t)")
        axes[1].set_title("Ground Truth (t+1)")
        axes[2].set_title("Predicted Frame (t+1)")

        v, omega = action.numpy()
        fig.suptitle(f"Sample {idx}  |  Action: Vel={v:.2f}, Omega={omega:.2f}")
        fig.canvas.draw_idle()

    def next_sample(event=None):
        state["idx"] = np.random.randint(len(dataset))
        show_sample(state["idx"])

    btn.on_clicked(next_sample)

    def on_key(event):
        if event.key in ('n', 'right', ' '):
            next_sample()

    fig.canvas.mpl_connect('key_press_event', on_key)

    show_sample(state["idx"])
    plt.show()


run_visualiser(model, dataset, device)
