import torch
import numpy as np
import matplotlib
matplotlib.use("TkAgg")  # works without libgtk; fall back to "Qt5Agg" if needed
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image

from world_model_poc import WorldModelPoC
from amsterdam_dataset import AmsterdamDataset

### Interaktiv "körning" av world model.
### Kontroller:
###   W / Pil upp      – kör rakt fram (0° sväng)
###   A / Pil vänster  – sväng 1° vänster
###   D / Pil höger    – sväng 1° höger
###   Q / ESC          – avsluta

VELOCITY = 4.0
STEER_STEP = 3.0  # grader per knapptryckning

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = WorldModelPoC().to(device)
model.load_state_dict(torch.load("resources/world_model_final.pth", map_location=device))
model.eval()

dataset = AmsterdamDataset("resources/amsterdam_sequences_road_following.npz")

# --- Starta från en slumpmässig frame ---
curr_f, _, _ = dataset[np.random.randint(len(dataset))]
curr_f = curr_f.unsqueeze(0).to(device)

print("Styr world modellen med tangentbordet.")
print("  W / Pil upp      – kör rakt fram")
print("  A / Pil vänster  – sväng vänster")
print("  D / Pil höger    – sväng höger")
print("  Q / ESC          – avsluta")

fig, ax = plt.subplots(figsize=(5, 5))
fig.canvas.manager.set_window_title("World Model Driver")
ax.axis("off")

def get_frame_rgb(tensor):
    return tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()

im_display = ax.imshow(get_frame_rgb(curr_f), interpolation="nearest")
title = ax.set_title("Steering: +0.0°  |  W=forward  A=left  D=right  Q=quit",
                     fontsize=9)

# --- Car overlay: load car.png, rotate 90° CCW, place at centre ---
car_img = np.array(Image.open("car.png").convert("RGBA").rotate(90, expand=True))
imagebox = OffsetImage(car_img, zoom=0.04)   # zoom controls size; tweak as needed
imagebox.image.axes = ax
car_annotation = AnnotationBbox(
    imagebox,
    (63.5, 63.5),          # centre of the 128×128 frame
    xycoords="data",
    frameon=False,
    zorder=5,
)
ax.add_artist(car_annotation)

plt.tight_layout()

def on_key(event):
    global curr_f

    if event.key in ('q', 'escape'):
        plt.close()
        return

    key_map = {
        'w': 0.0,
        'up': 0.0,
        'a': -STEER_STEP,
        'left': -STEER_STEP,
        'd': STEER_STEP,
        'right': STEER_STEP,
    }
    if event.key not in key_map:
        return

    omega = key_map[event.key]

    with torch.no_grad():
        v_t = torch.tensor([[VELOCITY]], dtype=torch.float32).to(device)
        o_t = torch.tensor([[omega]], dtype=torch.float32).to(device)
        act = torch.cat([v_t, o_t], dim=1)
        curr_f = model(curr_f, act)

    im_display.set_data(get_frame_rgb(curr_f))
    dir_label = "forward" if omega == 0.0 else ("left" if omega < 0 else "right")
    title.set_text(f"Steering: {omega:+.1f}°  ({dir_label})  |  W=forward  A=left  D=right  Q=quit")
    fig.canvas.draw_idle()

fig.canvas.mpl_connect("key_press_event", on_key)
plt.show()
