import os
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

from datasets import PatchSet
from models import SwinSTFM

# -----------------------------
# Configuration
# -----------------------------
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() else "cpu")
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
train_dir = "/Users/sharo2/Downloads/LGC/LGC_Train"
npz_files = sorted([os.path.join(train_dir, f) for f in os.listdir(train_dir) if f.endswith('.npz')])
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
# Visualization: temporal dynamics including prediction
# -----------------------------
def plot_temporal_with_prediction(temporal_patch, gt_tensor, pred_tensor, sample_idx, save_path=None):
    """
    Plot mean pixel intensity per band over 3 timesteps: Input(t-2), Input(t-1), GT(t)
    Includes predicted GT for comparison.
    """
    temporal_patch = temporal_patch.cpu().numpy()
    gt_tensor = gt_tensor.cpu().numpy()
    pred_tensor = pred_tensor.cpu().numpy()

    num_bands = gt_tensor.shape[0]
    timesteps = 3
    # Reshape temporal patch to [timesteps, bands, H, W]
    temporal_patch = temporal_patch.reshape(timesteps, num_bands, temporal_patch.shape[1], temporal_patch.shape[2])
    
    # Compute mean pixel intensity per band
    mean_vals = []
    for t in range(timesteps-1):  # Input t-2, t-1
        mean_vals.append(np.mean(temporal_patch[t], axis=(1,2)))
    mean_vals = np.array(mean_vals)  # [2, bands]
    gt_mean = np.mean(gt_tensor, axis=(1,2))  # GT
    pred_mean = np.mean(pred_tensor, axis=(1,2))  # Predicted GT

    plt.figure(figsize=(10,6))
    for b in range(num_bands):
        plt.plot(
            ["Input t-2", "Input t-1", "GT t"], 
            np.concatenate([mean_vals[:,b], [gt_mean[b]]]), 
            marker='o', label=f'Band {b+1} (GT)'
        )
        plt.plot(
            ["Input t-2", "Input t-1", "GT t"], 
            np.concatenate([mean_vals[:,b], [pred_mean[b]]]), 
            marker='x', linestyle='--', label=f'Band {b+1} (Pred)'
        )
    plt.title(f"Temporal Dynamics with Prediction - Sample {sample_idx+1}")
    plt.ylabel("Mean Pixel Intensity")
    plt.xlabel("Timestep")
    plt.legend(bbox_to_anchor=(1.05,1), loc='upper left')
    plt.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    plt.close()

# -----------------------------
# Run temporal difference plots
# -----------------------------
output_dir = "temporal_diff_plots_pred"
os.makedirs(output_dir, exist_ok=True)

with torch.no_grad():
    for i, (temporal_patch, gt_mask) in enumerate(test_loader):
        if i >= NUM_SAMPLES:
            break

        if isinstance(temporal_patch, (list, tuple)):
            temporal_patch = temporal_patch[0]
        if isinstance(gt_mask, (list, tuple)):
            gt_mask = gt_mask[0]

        if temporal_patch.dim() == 5: temporal_patch = temporal_patch.squeeze(0)
        if gt_mask.dim() == 5: gt_mask = gt_mask.squeeze(0)
        if temporal_patch.dim() == 3: temporal_patch = temporal_patch.unsqueeze(0)
        if gt_mask.dim() == 3: gt_mask = gt_mask.unsqueeze(0)

        temporal_patch = temporal_patch.float().to(DEVICE)
        gt_mask = gt_mask.float().to(DEVICE)

        gt = temporal_patch[:, :6, :, :]  # GT is first 6 channels
        input_patch = temporal_patch  # full 3 timesteps

        # Forward pass to get prediction
        pred = model(input_patch, input_patch, input_patch)  # [B, 6, H, W]

        save_path = os.path.join(output_dir, f"sample_{i+1}.png")
        plot_temporal_with_prediction(input_patch[0], gt[0], pred[0], i, save_path=save_path)

print(f"\nTemporal plots with predictions saved to {output_dir}/")
