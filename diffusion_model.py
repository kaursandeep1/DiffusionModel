import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image, make_grid
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Check for CUDA (NVIDIA GPU)
if torch.cuda.is_available():
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f" Using NVIDIA GPU: {gpu_name}")
else:
    device = torch.device("cpu")
    print(" Using CPU")

###########################################
# 1. NOISE SCHEDULER
###########################################

class NoiseScheduler:
    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02):
        self.T = T
        self.register_buffer('betas', torch.linspace(beta_start, beta_end, T))
        self.register_buffer('alphas', 1 - self.betas)
        self.register_buffer('alpha_bars', torch.cumprod(self.alphas, dim=0))
    
    def register_buffer(self, name, tensor):
        self.__dict__[name] = tensor
        
    def to(self, device):
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alpha_bars = self.alpha_bars.to(device)
        return self
        
    def add_noise(self, x_0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_0)
        
        t = t.to(x_0.device)
        alpha_bar_t = self.alpha_bars[t].reshape(-1, 1, 1, 1)
        x_t = torch.sqrt(alpha_bar_t) * x_0 + torch.sqrt(1 - alpha_bar_t) * noise
        return x_t, noise
    
    def sample_prev_timestep(self, x_t, noise_pred, t):
        t = t.to(x_t.device)
        
        alpha = self.alphas[t].reshape(-1, 1, 1, 1)
        alpha_bar = self.alpha_bars[t].reshape(-1, 1, 1, 1)
        
        if t.min() > 0:
            alpha_bar_prev = self.alpha_bars[t-1].reshape(-1, 1, 1, 1)
        else:
            alpha_bar_prev = torch.ones_like(alpha_bar)
        
        beta_t = 1 - alpha
        posterior_variance = beta_t * (1 - alpha_bar_prev) / (1 - alpha_bar)
        noise_coef = beta_t / torch.sqrt(1 - alpha_bar)
        mean = 1 / torch.sqrt(alpha) * (x_t - noise_coef * noise_pred)
        
        if t.min() > 0:
            noise = torch.randn_like(x_t)
            return mean + torch.sqrt(posterior_variance) * noise
        else:
            return mean


###########################################
# 2. TIME EMBEDDING
###########################################

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.linear1 = nn.Linear(dim, dim * 4)
        self.linear2 = nn.Linear(dim * 4, dim)
        
    def forward(self, t):
        half_dim = self.dim // 2
        emb = torch.log(torch.tensor(10000., device=t.device)) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        
        emb = F.relu(self.linear1(emb))
        emb = self.linear2(emb)
        return emb


###########################################
# 3. CONV BLOCK
###########################################

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim=128):
        super().__init__()
        self.time_mlp = nn.Linear(time_dim, out_channels)
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        
    def forward(self, x, t):
        h = self.conv1(x)
        h = self.bn1(h)
        h = F.relu(h)
        
        time_emb = F.relu(self.time_mlp(t))
        h = h + time_emb.unsqueeze(-1).unsqueeze(-1)
        
        h = self.conv2(h)
        h = self.bn2(h)
        h = F.relu(h)
        
        return h + self.skip(x)


###########################################
# 4. U-NET (Completely redesigned for MNIST)
###########################################

class UNet(nn.Module):
    """
    Simplified U-Net for MNIST 28x28 images
    """
    def __init__(self, in_channels=1, out_channels=1, time_dim=128, base_channels=32):
        super().__init__()
        
        # Time embedding
        self.time_embed = TimeEmbedding(time_dim)
        
        # Initial convolution
        self.inc = nn.Conv2d(in_channels, base_channels, 3, padding=1)
        
        # Encoder
        # Level 1: 28x28 -> 14x14
        self.enc1 = ConvBlock(base_channels, base_channels, time_dim)
        self.pool1 = nn.MaxPool2d(2)
        
        # Level 2: 14x14 -> 7x7
        self.enc2 = ConvBlock(base_channels, base_channels * 2, time_dim)
        self.pool2 = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = ConvBlock(base_channels * 2, base_channels * 4, time_dim)
        
        # Decoder
        # Level 2 up: 7x7 -> 14x14
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 4, stride=2, padding=1)
        self.dec2 = ConvBlock(base_channels * 4, base_channels * 2, time_dim)  # *4 because we concat with enc2
        
        # Level 1 up: 14x14 -> 28x28
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, 4, stride=2, padding=1)
        self.dec1 = ConvBlock(base_channels * 2, base_channels, time_dim)  # *2 because we concat with enc1
        
        # Output
        self.outc = nn.Conv2d(base_channels, out_channels, 1)
        
    def forward(self, x, t):
        # Time embedding
        t_emb = self.time_embed(t)
        
        # Initial convolution
        x = self.inc(x)                    # [B, 32, 28, 28]
        
        # Encoder with skip connections
        x1 = self.enc1(x, t_emb)           # [B, 32, 28, 28]
        x = self.pool1(x1)                  # [B, 32, 14, 14]
        
        x2 = self.enc2(x, t_emb)            # [B, 64, 14, 14]
        x = self.pool2(x2)                   # [B, 64, 7, 7]
        
        # Bottleneck
        x = self.bottleneck(x, t_emb)       # [B, 128, 7, 7]
        
        # Decoder with skip connections
        # First up: 7x7 -> 14x14
        x = self.up2(x)                      # [B, 64, 14, 14]
        x = torch.cat([x, x2], dim=1)        # [B, 64+64=128, 14, 14]
        x = self.dec2(x, t_emb)              # [B, 64, 14, 14]
        
        # Second up: 14x14 -> 28x28
        x = self.up1(x)                      # [B, 32, 28, 28]
        x = torch.cat([x, x1], dim=1)        # [B, 32+32=64, 28, 28]
        x = self.dec1(x, t_emb)              # [B, 32, 28, 28]
        
        # Output
        return self.outc(x)                  # [B, 1, 28, 28]


###########################################
# 5. DIFFUSION MODEL
###########################################

class DiffusionModel:
    def __init__(self, device='cuda'):
        self.device = device
        print(f"Using device: {device}")
        
        # Model
        self.unet = UNet(base_channels=32).to(device)
        
        # Noise scheduler
        self.noise_scheduler = NoiseScheduler(T=1000)
        self.noise_scheduler.to(device)
        
        # Training history
        self.loss_history = []
        self.val_loss_history = []
        
    def train(self, train_loader, val_loader=None, epochs=50, lr=1e-4):
        optimizer = optim.Adam(self.unet.parameters(), lr=lr)
        
        print("Starting Diffusion Model Training...")
        print(f"Total steps per epoch: {len(train_loader)}")
        
        for epoch in range(epochs):
            self.unet.train()
            epoch_loss = 0
            
            pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
            for batch_idx, (images, _) in enumerate(pbar):
                images = images.to(self.device)
                
                t = torch.randint(0, self.noise_scheduler.T, (images.shape[0],), device=self.device)
                noise = torch.randn_like(images)
                
                noisy_images, _ = self.noise_scheduler.add_noise(images, t, noise)
                predicted_noise = self.unet(noisy_images, t.float())
                
                loss = F.mse_loss(predicted_noise, noise)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            avg_loss = epoch_loss / len(train_loader)
            self.loss_history.append(avg_loss)
            
            if val_loader:
                val_loss = self.validate(val_loader)
                self.val_loss_history.append(val_loss)
                print(f'Epoch {epoch+1}: Train Loss = {avg_loss:.4f}, Val Loss = {val_loss:.4f}')
            else:
                print(f'Epoch {epoch+1}: Loss = {avg_loss:.4f}')
            
            if (epoch + 1) % 10 == 0:
                self.sample_and_save(epoch + 1)
    
    def validate(self, val_loader):
        self.unet.eval()
        val_loss = 0
        
        with torch.no_grad():
            for images, _ in val_loader:
                images = images.to(self.device)
                t = torch.randint(0, self.noise_scheduler.T, (images.shape[0],), device=self.device)
                noise = torch.randn_like(images)
                noisy_images, _ = self.noise_scheduler.add_noise(images, t, noise)
                predicted_noise = self.unet(noisy_images, t.float())
                val_loss += F.mse_loss(predicted_noise, noise).item()
        
        return val_loss / len(val_loader)
    
    @torch.no_grad()
    def sample(self, num_images=64, progress=True):
        self.unet.eval()
        
        x = torch.randn(num_images, 1, 28, 28).to(self.device)
        
        iterator = reversed(range(self.noise_scheduler.T))
        if progress:
            iterator = tqdm(iterator, desc='Sampling', total=self.noise_scheduler.T)
        
        for t in iterator:
            t_batch = torch.full((num_images,), t, device=self.device, dtype=torch.long)
            predicted_noise = self.unet(x, t_batch.float())
            x = self.noise_scheduler.sample_prev_timestep(x, predicted_noise, t_batch)
        
        return torch.clamp(x, 0, 1)
    
    def sample_and_save(self, epoch):
        os.makedirs('samples', exist_ok=True)
        samples = self.sample(num_images=64, progress=False)
        grid = make_grid(samples, nrow=8, normalize=True)
        save_image(grid, f'samples/epoch_{epoch}.png')
        print(f"Saved samples to samples/epoch_{epoch}.png")


###########################################
# 6. DATA PREPARATION
###########################################

def prepare_data(batch_size=128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    return train_loader, test_loader


###########################################
# 7. MAIN
###########################################

def main():
    print("=" * 60)
    print("DIFFUSION MODEL IMPLEMENTATION")
    print("=" * 60)
    
    # Create directories
    os.makedirs('samples', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    
    # Prepare data
    print("\n[1] Preparing MNIST dataset...")
    train_loader, test_loader = prepare_data(batch_size=128)
    
    # Initialize model
    print("\n[2] Initializing Diffusion Model...")
    diffusion_model = DiffusionModel(device=device)
    
    # Print model info
    total_params = sum(p.numel() for p in diffusion_model.unet.parameters())
    print(f"Total parameters: {total_params:,}")
    print(f"Noise schedule: Linear (T=1000)")
    
    # Train
    print("\n[3] Starting training...")
    diffusion_model.train(train_loader, val_loader=test_loader, epochs=50)
    
    # Generate final samples
    print("\n[4] Generating final samples...")
    samples = diffusion_model.sample(num_images=64)
    
    # Plot training history
    print("\n[5] Plotting training history...")
    plt.figure(figsize=(10, 5))
    plt.plot(diffusion_model.loss_history, label='Train Loss')
    if diffusion_model.val_loss_history:
        plt.plot(diffusion_model.val_loss_history, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training History')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_history.png')
    plt.show()
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    
    return diffusion_model


if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    model = main()
