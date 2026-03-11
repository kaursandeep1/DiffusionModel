import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import gradio as gr
import io
from PIL import Image
import os
from torchvision.utils import make_grid
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Set environment variable
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# Set device
if torch.cuda.is_available():
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Using NVIDIA GPU: {gpu_name}")
else:
    device = torch.device("cpu")
    print("Using CPU")

###########################################
# IMPORT YOUR MODELS
###########################################

# Import Diffusion Model
from DM import DiffusionModel, UNet, NoiseScheduler

# VAE Model (your actual VAE - replace with your implementation)
class VAE(nn.Module):
    """VAE model - Replace with your actual VAE implementation"""
    def __init__(self, latent_size=2):
        super().__init__()
        self.latent_size = latent_size
        # Simple encoder
        self.encoder = nn.Sequential(
            nn.Linear(784, 400),
            nn.ReLU(),
            nn.Linear(400, 200),
            nn.ReLU()
        )
        self.fc_mu = nn.Linear(200, latent_size)
        self.fc_logvar = nn.Linear(200, latent_size)
        
        # Simple decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_size, 200),
            nn.ReLU(),
            nn.Linear(200, 400),
            nn.ReLU(),
            nn.Linear(400, 784),
            nn.Sigmoid()
        )
    
    def encode(self, x):
        x = x.view(-1, 784)
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)
    
    def decode(self, z):
        return self.decoder(z).view(-1, 1, 28, 28)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar, z

###########################################
# LOAD MODELS
###########################################

# Load diffusion model (trained)
print("Loading Diffusion Model...")
diffusion_model = DiffusionModel(device=device)

# Load VAE model
print("Loading VAE Model...")
vae_model = VAE(latent_size=2).to(device)
# Uncomment when you have your trained VAE weights:
# vae_model.load_state_dict(torch.load('path_to_your_vae_weights.pth'))
vae_model.eval()

###########################################
# VISUALIZATION FUNCTIONS
###########################################

def tensor_to_pil(tensor):
    """Convert torch tensor to PIL image"""
    if tensor.dim() == 4:
        grid = make_grid(tensor, nrow=8, normalize=True)
    else:
        grid = tensor
    grid = grid.cpu().detach().clamp(0, 1)
    grid = grid.permute(1, 2, 0).numpy()
    return Image.fromarray((grid * 255).astype(np.uint8))

def generate_comparison(num_samples=64):
    """Generate samples from both models and return images"""
    results = {}
    
    # Diffusion samples
    with torch.no_grad():
        diff_samples = diffusion_model.sample(num_images=num_samples, progress=False)
        results['diffusion'] = tensor_to_pil(diff_samples)
    
    # VAE samples
    with torch.no_grad():
        z = torch.randn(num_samples, vae_model.latent_size).to(device)
        vae_samples = vae_model.decode(z)
        results['vae'] = tensor_to_pil(vae_samples)
    
    return results

def plot_latent_space():
    """Plot VAE latent space with digit clusters"""
    from torchvision import datasets, transforms
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1000, shuffle=False)
    
    # Get latent representations
    all_mu = []
    all_labels = []
    
    vae_model.eval()
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            mu, _ = vae_model.encode(images)
            all_mu.append(mu.cpu())
            all_labels.append(labels)
    
    all_mu = torch.cat(all_mu).numpy()
    all_labels = torch.cat(all_labels).numpy()
    
    # Create plotly figure
    fig = go.Figure()
    
    # Define colors for each digit (0-9)
    colors = ['#FF0000', '#00FF00', '#0000FF', '#FF00FF', '#00FFFF', 
              '#FFFF00', '#FFA500', '#800080', '#008000', '#800000']
    
    # Add traces for each digit
    for digit in range(10):
        mask = all_labels == digit
        if mask.sum() > 0:
            fig.add_trace(go.Scatter(
                x=all_mu[mask, 0],
                y=all_mu[mask, 1],
                mode='markers',
                name=f'Digit {digit}',
                marker=dict(
                    size=4, 
                    color=colors[digit], 
                    opacity=0.6
                ),
                hovertemplate=f'Digit: {digit}<br>z1: %{{x:.2f}}<br>z2: %{{y:.2f}}<extra></extra>'
            ))
    
    fig.update_layout(
        title='VAE Latent Space (2D)',
        xaxis_title='z1',
        yaxis_title='z2',
        hovermode='closest',
        width=600,
        height=500,
        showlegend=True,
        template='plotly_white'
    )
    
    return fig

def plot_interpolation():
    """Show interpolation between digits"""
    vae_model.eval()
    
    from torchvision import datasets, transforms
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    
    # Get samples of digit 3 and 4
    digit3_samples = []
    digit4_samples = []
    
    for img, label in test_dataset:
        if label == 3 and len(digit3_samples) < 10:
            digit3_samples.append(img.to(device))
        if label == 4 and len(digit4_samples) < 10:
            digit4_samples.append(img.to(device))
        if len(digit3_samples) >= 10 and len(digit4_samples) >= 10:
            break
    
    if len(digit3_samples) == 0 or len(digit4_samples) == 0:
        # Return a blank image if no samples found
        return Image.new('L', (280, 28), color=128)
    
    # Encode to get latent means
    with torch.no_grad():
        z3 = torch.stack([vae_model.encode(img.unsqueeze(0))[0] for img in digit3_samples]).mean(0)
        z4 = torch.stack([vae_model.encode(img.unsqueeze(0))[0] for img in digit4_samples]).mean(0)
    
    # Interpolate
    alphas = np.linspace(0, 1, 10)
    interpolations = []
    
    for alpha in alphas:
        z = (1 - alpha) * z3 + alpha * z4
        img = vae_model.decode(z)
        interpolations.append(img.cpu())
    
    interpolations = torch.cat(interpolations)
    grid = make_grid(interpolations, nrow=10, normalize=True)
    
    return tensor_to_pil(grid)

def plot_training_curves():
    """Plot training history for both models"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Diffusion loss
    if hasattr(diffusion_model, 'loss_history') and diffusion_model.loss_history:
        ax1.plot(diffusion_model.loss_history, label='Train', color='blue')
        if hasattr(diffusion_model, 'val_loss_history') and diffusion_model.val_loss_history:
            ax1.plot(diffusion_model.val_loss_history, label='Validation', color='orange')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('MSE Loss')
        ax1.set_title('Diffusion Model Training')
        ax1.legend()
        ax1.grid(True)
    
    # VAE loss (placeholder)
    vae_losses = [2.5, 1.8, 1.4, 1.2, 1.1, 1.0, 0.95, 0.92, 0.9, 0.88]
    ax2.plot(vae_losses, label='VAE Loss', color='green')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.set_title('VAE Training')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    
    # Convert to PIL
    canvas = FigureCanvas(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100)
    buf.seek(0)
    plt.close(fig)
    return Image.open(buf)

###########################################
# GRADIO INTERFACE FUNCTIONS
###########################################

def generate_images(num_images):
    """Generate images from both models"""
    results = generate_comparison(num_samples=num_images)
    return results['vae'], results['diffusion']

def generate_interactive_latent(point=None):
    """Generate image from latent point"""
    if point is None:
        point = (0, 0)
    
    vae_model.eval()
    with torch.no_grad():
        z = torch.tensor([[point[0], point[1]]]).float().to(device)
        img = vae_model.decode(z)
    
    return tensor_to_pil(img)

# Custom CSS for better styling
custom_css = """
.gradio-container {
    max-width: 1200px !important;
    margin: auto !important;
}
h1 {
    text-align: center;
    color: #2c3e50;
    font-size: 2.5em;
    margin-bottom: 0.2em;
}
.subtitle {
    text-align: center;
    color: #7f8c8d;
    font-size: 1.2em;
    margin-bottom: 2em;
}
.model-card {
    border-radius: 10px;
    padding: 20px;
    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
}
.vae-card {
    background-color: #e8f4f8;
}
.diffusion-card {
    background-color: #f0e8f8;
}
"""

###########################################
# GRADIO INTERFACE
###########################################

# Create Gradio interface
with gr.Blocks(title="VAE vs Diffusion Model Comparison", theme=gr.themes.Soft()) as demo:
    gr.HTML(f"<style>{custom_css}</style>")
    gr.Markdown("# 🎨 VAE vs Diffusion Model: Interactive Comparison")
    gr.Markdown("### Explore the differences between two generative models side by side")
    
    with gr.Tab("🖼️ Image Generation"):
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Settings")
                num_images = gr.Slider(minimum=1, maximum=64, value=16, step=1, label="Number of Images")
                generate_btn = gr.Button("🎲 Generate New Images", variant="primary", size="lg")
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Variational Autoencoder (VAE)")
                gr.Markdown("⚡ Fast generation • 🌀 Smooth latent space • 🌫️ Slightly blurry")
                vae_output = gr.Image(label="VAE Generated Digits", height=300)
            
            with gr.Column(scale=1):
                gr.Markdown("### Diffusion Model")
                gr.Markdown("🎯 High quality • 🔍 Detailed • 🐢 Slower generation")
                diff_output = gr.Image(label="Diffusion Generated Digits", height=300)
        
        generate_btn.click(
            generate_images,
            inputs=[num_images],
            outputs=[vae_output, diff_output]
        )
    
    with gr.Tab("🧠 Latent Space Analysis"):
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### VAE Latent Space (2D)")
                gr.Markdown("Each point represents a digit. Colors show digit classes.")
                latent_plot = gr.Plot(value=plot_latent_space, label="Latent Space Visualization")
            
            with gr.Column(scale=1):
                gr.Markdown("### Interactive Latent Explorer")
                gr.Markdown("Click on the latent space to generate the corresponding digit")
                
                with gr.Row():
                    z1 = gr.Number(value=0, label="z1", step=0.1)
                    z2 = gr.Number(value=0, label="z2", step=0.1)
                
                latent_img = gr.Image(label="Generated from Latent Point", height=200)
                
                with gr.Row():
                    update_btn = gr.Button("🔄 Update", variant="primary")
                    random_btn = gr.Button("🎲 Random Point")
        
        def update_from_latent(z1, z2):
            return generate_interactive_latent((z1, z2))
        
        def random_point():
            z1 = float(np.random.randn() * 2)
            z2 = float(np.random.randn() * 2)
            return z1, z2, generate_interactive_latent((z1, z2))
        
        update_btn.click(update_from_latent, inputs=[z1, z2], outputs=[latent_img])
        random_btn.click(random_point, outputs=[z1, z2, latent_img])
    
    with gr.Tab("🔄 Interpolation"):
        gr.Markdown("### Smooth transition between digits (VAE)")
        gr.Markdown("Moving from digit '3' to '4' - showing latent space continuity")
        interp_output = gr.Image(value=plot_interpolation, label="Interpolation")
    
    with gr.Tab("📊 Training History"):
        gr.Markdown("### Model Training Comparison")
        curves_output = gr.Image(value=plot_training_curves, label="Training Curves")
    
    with gr.Tab("ℹ️ About"):
        gr.Markdown("""
        ## About This Project
        
        This interactive dashboard compares two generative models:
        
        ### 🌀 Variational Autoencoder (VAE)
        - **Strengths**: Fast generation, smooth latent space, good for interpolation
        - **Weaknesses**: Blurry outputs, limited detail
        - **Best for**: Applications needing speed and latent space manipulation
        
        ### 🎯 Diffusion Model
        - **Strengths**: High quality, detailed images, state-of-the-art results
        - **Weaknesses**: Slow generation (1000 steps), computationally expensive
        - **Best for**: Quality-critical applications
        
        ### 📊 Key Differences
        | Aspect | VAE | Diffusion |
        |--------|-----|-----------|
        | Speed | ⚡ Fast | 🐢 Slow |
        | Quality | 🌫️ Blurry | 🎯 Sharp |
        | Training | Stable | Moderate |
        | Latent Space | ✅ Yes | ❌ No |
        
        ### 🎮 How to Use
        1. **Image Generation**: Generate samples from both models
        2. **Latent Space**: Explore VAE's 2D latent space
        3. **Interpolation**: See smooth transitions between digits
        4. **Training Curves**: Compare training progress
        """)

# Launch the app
if __name__ == "__main__":
    print("="*60)
    print("LAUNCHING INTERACTIVE COMPARISON DASHBOARD")
    print("="*60)
    print("\n📊 Dashboard will open in your browser...")
    print("🏠 Local URL: http://127.0.0.1:7860")
    print("\n💡 Tips:")
    print("  - Generate images from both models")
    print("  - Explore the 2D latent space")
    print("  - Try interpolation between digits")
    print("  - Compare training curves")
    print("\n" + "="*60)
    
    demo.launch(share=False, server_name="127.0.0.1", server_port=7860)
