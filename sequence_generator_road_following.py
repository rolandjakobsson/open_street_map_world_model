import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt

### Denna fil läser en karta och genererar sekvenser av bilder (frames) och tillhörande actions
### (velocity, steering) genom att "köra" på den inlästa kartan. Sekvenserna är av formatet .npz
### (numpy save).

from PIL import Image
# Höj gränsen för att tillåta din mega-karta
Image.MAX_IMAGE_PIXELS = None

class MapExplorer:
    def __init__(self, map_path, crop_size=128):
        # Ladda mega-map
        self.img = np.array(Image.open(map_path).convert('RGB'))
        self.crop_size = crop_size
        self.h, self.w, _ = self.img.shape
        
    def get_ego_view(self, x, y, angle):
        """Extraherar en roterad crop där 'angle' är uppåt."""
        # Vi tar en större bit först för att undvika svarta hörn vid rotation
        sz = int(self.crop_size * 1.5)
        
        # Säkerställ att vi inte går utanför bildens kanter
        x_min, x_max = int(x - sz), int(x + sz)
        y_min, y_max = int(y - sz), int(y + sz)
        
        if x_min < 0 or y_min < 0 or x_max > self.w or y_max > self.h:
            return None # Utanför kartan
            
        crop = self.img[y_min:y_max, x_min:x_max]
        
        # Rotera
        center = (sz, sz)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(crop, M, (sz * 2, sz * 2))
        
        # Center crop till målstorlek
        start = sz - (self.crop_size // 2)
        end = start + self.crop_size
        return rotated[start:end, start:end]

    def is_on_road(self, x, y):
        """Kollar om koordinaten är väg-färgad (#BDA5A5 = RGB 189, 165, 165)."""
        pixel = self.img[int(y), int(x)]
        road_color = np.array([189, 165, 165])
        return np.all(np.abs(pixel[:3].astype(int) - road_color) < 20)

    def generate_dataset(self, num_seq=1000, seq_len=10):
        dataset_frames = []
        dataset_actions = [] # [velocity, d_theta]

        pbar = tqdm(total=num_seq)
        while len(dataset_frames) < num_seq:
            # 1. Hitta en slumpmässig startpunkt på en väg
            sx = np.random.randint(200, self.w - 200)
            sy = np.random.randint(200, self.h - 200)
            
            if not self.is_on_road(sx, sy):
                continue

            curr_x, curr_y = float(sx), float(sy)
            curr_angle = np.random.uniform(0, 360)
            
            seq_f = []
            seq_a = []
            valid_seq = True
            
            for t in range(seq_len):
                view = self.get_ego_view(curr_x, curr_y, curr_angle)
                if view is None:
                    valid_seq = False; break
                
                seq_f.append(view)

                # 2. Skapa en "action" (hastighet och sväng)
                # Föreslå lite brusig körning framåt, men korrigera om vi hamnar utanför vägen
                v = 5.0  # pixlar per steg
                proposed_d_theta = np.random.normal(0, 1.0)  # grader

                # Beräkna kandidatvinkel och nästa position
                candidate_angle = curr_angle + proposed_d_theta
                rad = np.deg2rad(candidate_angle)
                next_x = curr_x + v * np.sin(rad)
                next_y = curr_y - v * np.cos(rad)

                # Om nästa steg hamnar utanför vägen: sök efter en vinkel som håller oss på vägen
                if not self.is_on_road(next_x, next_y):
                    found = False
                    for delta in range(1, 8):
                        for sign in (1, -1):
                            trial_angle = curr_angle + sign * delta
                            rad = np.deg2rad(trial_angle)
                            tx = curr_x + v * np.sin(rad)
                            ty = curr_y - v * np.cos(rad)
                            if self.is_on_road(tx, ty):
                                candidate_angle = trial_angle
                                next_x, next_y = tx, ty
                                found = True
                                break
                        if found:
                            break
                    if not found:
                        valid_seq = False
                        break

                d_theta = candidate_angle - curr_angle
                seq_a.append([v, d_theta])

                # 3. Uppdatera fysik (Enkel unicykel-modell)
                # OBS: I bildkoordinater är 0 grader 'UPP' (-Y)
                curr_x, curr_y = next_x, next_y
                curr_angle = candidate_angle

            if valid_seq and self.is_on_road(curr_x, curr_y):
                dataset_frames.append(seq_f)
                dataset_actions.append(seq_a)
                pbar.update(1)

        return np.array(dataset_frames), np.array(dataset_actions)

# --- KÖRNING ---
explorer = MapExplorer("resources/mega_map_cropped.png", crop_size=128)
frames, actions = explorer.generate_dataset(num_seq=2000, seq_len=15)

# Spara för hackathonet
np.savez_compressed("resources/amsterdam_sequences_road_following.npz", frames=frames, actions=actions)
print(f"Dataset klart! Form: {frames.shape}")