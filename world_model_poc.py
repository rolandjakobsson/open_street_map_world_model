import torch
import torch.nn as nn

### Denna fil innehåller definitionen av vår World Model, som är en enkel autoencoder-liknande arkitektur.
### Den tar in en bild (frame) och en action (velocity, steering), och försöker prediktera nästa bild (nästa frame) baserat på dessa. 

class WorldModelPoC(nn.Module):
    def __init__(self, latent_dim=256, action_dim=2):
        super(WorldModelPoC, self).__init__()

        # Encoder: 128x128 -> latent_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),   # 64x64
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),  # 32x32
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), # 16x16
            nn.ReLU(),
            nn.Conv2d(128, 256, 4, stride=2, padding=1), # 8x8
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, latent_dim)
        )

        # Action bridge: Kombinerar latent space med hastighet/sväng
        self.action_phi = nn.Linear(latent_dim + action_dim, latent_dim)

        # Decoder: latent_dim -> 128x128
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256 * 8 * 8),
            nn.Unflatten(1, (256, 8, 8)),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1), # 16x16
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),  # 32x32
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),   # 64x64
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),    # 128x128
            nn.Sigmoid()  # Vi vill ha ut värden mellan 0 och 1 (pixlar)
        )

    def forward(self, x, action):
        z = self.encoder(x)
        z_action = torch.cat([z, action], dim=1)
        z_next = self.action_phi(z_action)
        return self.decoder(z_next)
