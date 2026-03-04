import cv2
import torch
import numpy as np

from world_model_poc import WorldModelPoC
from amsterdam_dataset import AmsterdamDataset

### Denna fil skapar en "dröm" genom att starta från en slumpmässig bild
### och sedan iterativt mata in den i modellen för att generera nästa bild, 
### samtidigt som den applicerar en mjuk, sinusformad styrning för att se hur
### världen förändras över tid. Resultatet sparas som en MP4-video.

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = WorldModelPoC().to(device)
model.load_state_dict(torch.load("resources/world_model_final.pth", map_location=device))
model.eval()

dataset = AmsterdamDataset("resources/amsterdam_sequences_road_following.npz")



def dream_video(model, dataset, device, steps=200, output_name="dream_amsterdam.mp4"):
    model.eval()
    
    # 1. Ta en startbild från datasetet
    curr_f, action, _ = dataset[np.random.randint(len(dataset))]
    curr_f = curr_f.unsqueeze(0).to(device)
    
    dream_frames = []
    
    print(f"Genererar en dröm på {steps} steg...")
    
    with torch.no_grad():
        for i in range(steps):
            # Spara ner nuvarande frame för videon
            frame_np = curr_f.squeeze(0).permute(1, 2, 0).cpu().numpy()
            frame_np = (frame_np * 255).astype(np.uint8)
            # Konvertera RGB till BGR för OpenCV
            frame_bgr = cv2.cvtColor(frame_np, cv2.COLOR_RGB2BGR)
            dream_frames.append(frame_bgr)
            
            # 2. Skapa en mjuk kurva för dröm-aktionen
            # Vi låter den svänga lite mjukt för att se hur världen roterar
            v = torch.tensor([[4.0]], dtype=torch.float32).to(device)
            omega = torch.tensor([[np.sin(i / 5.0) * 3.0]], dtype=torch.float32).to(device) # Sinus-sväng
            act = torch.cat([v, omega], dim=1)
            
            # 3. Prediktera nästa frame
            next_f = model(curr_f, act)
            
            # 4. FEEDBACK LOOP: Nästa nuvarande frame är den vi precis drömde fram
            curr_f = next_f

    # Spara som MP4
    height, width, _ = dream_frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_name, fourcc, 10.0, (width, height))
    
    for frame in dream_frames:
        out.write(frame)
    out.release()
    print(f"Drömmen sparad som {output_name}")

# Kör drömmen!
dream_video(model, dataset, device)