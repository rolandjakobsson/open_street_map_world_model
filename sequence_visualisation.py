import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Button

### Denna fil visualiserar sekvenser av frames och tillhörande actions från datasetet.
### Den visualiserar INTE modellen utan bara den genererade träning/validerings datan.

def visualize_sequence(data_path):
    data = np.load(data_path)
    total_sequences = len(data['frames'])

    state = {"seq_idx": np.random.randint(0, total_sequences), "ani": None}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.subplots_adjust(bottom=0.15)

    # "Next" button
    ax_btn = fig.add_axes([0.45, 0.02, 0.12, 0.07])
    btn = Button(ax_btn, "Next  →\n(or press N)")

    current_arrow = [None]

    def load_sequence(seq_idx):
        frames = data['frames'][seq_idx]
        actions = data['actions'][seq_idx]

        # Stop previous animation
        if state["ani"] is not None:
            state["ani"].event_source.stop()

        ax1.cla()
        ax2.cla()
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        ax2.set_aspect('equal')
        ax2.set_title("Action (Steering)")

        im = ax1.imshow(frames[0])
        ax1.set_title(f"Sequence {seq_idx} / {total_sequences - 1}")
        ax1.axis('off')

        txt = ax2.text(0.1, 0.9, "", transform=ax2.transAxes)
        current_arrow[0] = None

        def update(i):
            im.set_data(frames[i])
            v, d_theta = actions[i]

            if current_arrow[0] is not None:
                current_arrow[0].remove()

            angle_rad = np.deg2rad(-d_theta * 10)
            dx = 0.3 * np.sin(angle_rad)
            dy = 0.3 * np.cos(angle_rad)
            current_arrow[0] = ax2.arrow(
                0.5, 0.2, dx, dy, head_width=0.05, head_length=0.1, fc='r', ec='r'
            )
            txt.set_text(f"Step: {i}\nVel: {v:.1f}\nd_theta: {d_theta:.2f}°")
            return [im, current_arrow[0], txt]

        state["ani"] = animation.FuncAnimation(
            fig, update, frames=len(frames), interval=200, blit=False
        )
        fig.canvas.draw_idle()

    def next_sequence(event=None):
        state["seq_idx"] = np.random.randint(0, total_sequences)
        load_sequence(state["seq_idx"])

    btn.on_clicked(next_sequence)

    def on_key(event):
        if event.key in ('n', 'right', ' '):
            next_sequence()

    fig.canvas.mpl_connect('key_press_event', on_key)

    load_sequence(state["seq_idx"])
    plt.show()


# Kör visualiseringen
visualize_sequence("resources/amsterdam_sequences_road_following.npz")