import os
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

from models import SwinSTFM
from datasets import PatchSet

# -----------------------------
# Configuration
# -----------------------------
# Device selection: prefer CUDA, then MPS (Apple Silicon), then CPU
if torch.cuda.is_available():
    DEVICE = "cuda"
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"
print(f"Using device: {DEVICE}")

MODEL_PATH = "/Users/sharo2/Downloads/LGC/experiment_best/epoch_best.pth"
NUM_SAMPLES = 5
BATCH_SIZE = 1
PATCH_SIZE = 128

# -----------------------------
# Load model
# -----------------------------
model = SwinSTFM().to(DEVICE)
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    print(f"Loaded model from {MODEL_PATH}")
else:
    print(f"Warning: Model file not found at {MODEL_PATH}, using untrained model")
model.eval()

# -----------------------------
# Load dataset
# -----------------------------
# Get list of .npz files from train directory
train_dir = "/Users/sharo2/Downloads/LGC/LGC_Train"
npz_files = sorted([
    os.path.join(train_dir, f)
    for f in os.listdir(train_dir)
    if f.endswith('.npz')
])

# Use first few files for visualization
test_dates = npz_files[:min(20, len(npz_files))]

test_dataset = PatchSet(
    root_dir=train_dir,
    image_dates=test_dates,
    image_size=[256, 256],
    patch_size=PATCH_SIZE,
    num_timesteps=3,
    channels_per_image=6
)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# -----------------------------
# Visualization function
# -----------------------------
def plot_sample(input_tensor, gt_tensor, pred_tensor, sample_idx, save_path=None):
    """
    Visualize input, ground truth, prediction, and difference map.
    input_tensor: [18, H, W] - full temporal patch (3 timesteps × 6 channels)
    gt_tensor: [6, H, W] - ground truth (first timestep, 6 channels)
    pred_tensor: [6, H, W] - prediction (6 channels)
    """
    # Handle dimensions
    if input_tensor.ndim == 4:
        input_tensor = input_tensor[0]
    if gt_tensor.ndim == 4:
        gt_tensor = gt_tensor[0]
    if pred_tensor.ndim == 4:
        pred_tensor = pred_tensor[0]
    
    # Move to CPU if necessary
    if input_tensor.device.type != 'cpu':
        input_tensor = input_tensor.cpu()
    if gt_tensor.device.type != 'cpu':
        gt_tensor = gt_tensor.cpu()
    if pred_tensor.device.type != 'cpu':
        pred_tensor = pred_tensor.cpu()
    
    # Normalize [-1,1] -> [0,1]
    input_np = (input_tensor[:6].numpy() + 1) / 2
    gt_np = (gt_tensor.numpy() + 1) / 2
    pred_np = (pred_tensor.detach().numpy() + 1) / 2
    
    # Difference map
    diff_np = pred_np - gt_np  # can range [-1,1], positive=over, negative=under

    num_bands = min(6, gt_np.shape[0], input_np.shape[0], pred_np.shape[0])
    num_rows = 2 + max(0, num_bands - 3)  # top row RGB, next row difference RGB, additional rows for bands 4-6
    
    fig, axes = plt.subplots(num_rows, 3, figsize=(15, 5 * num_rows))
    if num_rows == 1:
        axes = axes.reshape(1, -1)
    
    # Top row: RGB visualization
    axes[0,0].imshow(np.transpose(input_np[:3], (1,2,0)))
    axes[0,0].set_title("Input - First Timestep (RGB)")
    axes[0,0].axis("off")
    axes[0,1].imshow(np.transpose(gt_np[:3], (1,2,0)))
    axes[0,1].set_title("Ground Truth (RGB)")
    axes[0,1].axis("off")
    axes[0,2].imshow(np.transpose(pred_np[:3], (1,2,0)))
    axes[0,2].set_title("Prediction (RGB)")
    axes[0,2].axis("off")
    
    # Second row: difference map RGB
    axes[1,0].imshow(np.transpose(diff_np[:3], (1,2,0)), cmap='bwr', vmin=-0.5, vmax=0.5)
    axes[1,0].set_title("Diff (Input - GT)")  # optional
    axes[1,0].axis("off")
    axes[1,1].imshow(np.transpose(diff_np[:3], (1,2,0)), cmap='bwr', vmin=-0.5, vmax=0.5)
    axes[1,1].set_title("Diff (GT - Pred)")
    axes[1,1].axis("off")
    axes[1,2].imshow(np.transpose(diff_np[:3], (1,2,0)), cmap='bwr', vmin=-0.5, vmax=0.5)
    axes[1,2].set_title("Diff (Prediction - GT)")
    axes[1,2].axis("off")
    
    # Additional rows: single bands 4-6 and their diffs
    for band_idx in range(3, num_bands):
        row = (band_idx - 3) + 2
        axes[row,0].imshow(input_np[band_idx], cmap='gray')
        axes[row,0].set_title(f"Input Band {band_idx+1}")
        axes[row,0].axis("off")
        axes[row,1].imshow(gt_np[band_idx], cmap='gray')
        axes[row,1].set_title(f"GT Band {band_idx+1}")
        axes[row,1].axis("off")
        axes[row,2].imshow(pred_np[band_idx], cmap='gray')
        axes[row,2].set_title(f"Pred Band {band_idx+1}")
        axes[row,2].axis("off")
        
        # Optional: difference map per band
        # axes[row,2].imshow(diff_np[band_idx], cmap='bwr', vmin=-0.5, vmax=0.5)

    plt.suptitle(f"Sample {sample_idx+1}", fontsize=16)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    plt.close()


# -----------------------------
# Run qualitative evaluation
# -----------------------------
output_dir = "qualitative1results"
os.makedirs(output_dir, exist_ok=True)

with torch.no_grad():
    for i, (temporal_patch, gt_mask) in enumerate(test_loader):
        if i >= NUM_SAMPLES:
            break
        
        # Handle dimensions
        if isinstance(temporal_patch, (list, tuple)):
            temporal_patch = temporal_patch[0]
        if isinstance(gt_mask, (list, tuple)):
            gt_mask = gt_mask[0]
        
        # Handle dimension issues: DataLoader may add extra dimensions
        if temporal_patch.dim() == 5:
            if temporal_patch.shape[1] == 1:
                temporal_patch = temporal_patch.squeeze(1)
            else:
                temporal_patch = temporal_patch.squeeze(0)
        elif temporal_patch.dim() == 3:
            temporal_patch = temporal_patch.unsqueeze(0)
        
        if gt_mask.dim() == 5:
            if gt_mask.shape[1] == 1:
                gt_mask = gt_mask.squeeze(1)
            else:
                gt_mask = gt_mask.squeeze(0)
        elif gt_mask.dim() == 3:
            gt_mask = gt_mask.unsqueeze(0)
        
        # Convert to float32 and move to device
        temporal_patch = temporal_patch.float().to(DEVICE)
        gt_mask = gt_mask.float().to(DEVICE)
        
        # Forward pass: pass full temporal patch for all three inputs
        pred = model(temporal_patch, temporal_patch, temporal_patch)  # [B, 6, H, W]
        
        # Ground truth is first 6 channels of temporal_patch
        gt = temporal_patch[:, :6, :, :]  # [B, 6, H, W]
        
        # Apply mask if needed
        if gt_mask.shape[1] == 6:
            pred = pred * gt_mask
            gt = gt * gt_mask
        
        # Remove batch dimension for visualization
        input_viz = temporal_patch[0]  # [18, H, W]
        gt_viz = gt[0]  # [6, H, W]
        pred_viz = pred[0]  # [6, H, W]
        
        # Visualize
        save_path = os.path.join(output_dir, f"sample_{i+1}.png")
        plot_sample(input_viz, gt_viz, pred_viz, i, save_path=save_path)

print(f"\nQualitative evaluation complete! Results saved to {output_dir}/")