import torch
import random
from metrics_fast import compute_metrics
from models import SwinSTFM
from datasets import PatchSet
from torch.utils.data import DataLoader

# FAST VALIDATION SETTINGS
NUM_PATCHES = 32
PATCH_SIZE = 128
# Device selection: prefer CUDA, then MPS (Apple Silicon), then CPU
if torch.cuda.is_available():
    DEVICE = "cuda"
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"
print(f"Using device: {DEVICE}")

def get_random_patch(img, mask, size=128):
    # img and mask are [C, H, W]
    C, H, W = img.shape
    if H <= size or W <= size:
        return img, mask
    x = random.randint(0, H - size)
    y = random.randint(0, W - size)
    return img[:, x:x+size, y:y+size], mask[:, x:x+size, y:y+size]

def main():
    print("Loading dataset...")
    # Get list of .npz files from train directory
    import os
    train_dir = "/Users/sharo2/Downloads/LGC/LGC_Train"
    npz_files = sorted([
        os.path.join(train_dir, f)
        for f in os.listdir(train_dir)
        if f.endswith('.npz')
    ])
    
    # Use first few files for fast testing
    test_dates = npz_files[:min(10, len(npz_files))]
    
    dataset = PatchSet(
        root_dir=train_dir,
        image_dates=test_dates,
        image_size=[256, 256],
        patch_size=PATCH_SIZE,
        num_timesteps=3,
        channels_per_image=6
    )

    print("Loading model...")
    model = SwinSTFM().to(DEVICE)
    # Try to load model, but continue if file doesn't exist
    model_path = "/Users/sharo2/Downloads/LGC/experiment_best/epoch_best.pth"
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        print(f"Loaded model from {model_path}")
    else:
        print(f"Warning: Model file not found at {model_path}, using untrained model")
    model.eval()

    results = {
        "RMSE": [],
        "SSIM": [],
        "PSNR": [],
        "SAM": [],
        "CC": [],
        "ERGAS": []
    }

    print(f"\nRunning FAST VALIDATION on {NUM_PATCHES} patches...\n")

    for _ in range(NUM_PATCHES):
        idx = random.randint(0, len(dataset)-1)
        temporal_patch, gt_mask = dataset[idx]

        # Handle dimensions: temporal_patch should be [18, 128, 128], gt_mask [6, 128, 128]
        if temporal_patch.dim() == 4:
            temporal_patch = temporal_patch.squeeze(0)
        if gt_mask.dim() == 4:
            gt_mask = gt_mask.squeeze(0)
        
        # Convert to float32 before moving to device (MPS doesn't support float64)
        temporal_patch = temporal_patch.float().to(DEVICE)
        gt_mask = gt_mask.float().to(DEVICE)

        # Get random patch if needed (or use full patch)
        if temporal_patch.shape[1] > PATCH_SIZE or temporal_patch.shape[2] > PATCH_SIZE:
            tp, gt_mask_patch = get_random_patch(temporal_patch, gt_mask, PATCH_SIZE)
        else:
            tp = temporal_patch
            gt_mask_patch = gt_mask
        
        # Add batch dimension
        tp = tp.unsqueeze(0)  # [1, 18, 128, 128]
        
        # Model expects [B, 18, H, W] and returns [B, 6, H, W]
        with torch.no_grad():
            # Model forward: (c0, f0, c1) - pass same input for all three
            pred = model(tp, tp, tp)  # [1, 6, 128, 128]

        # Target is first 6 channels of temporal_patch
        gt = tp[:, :6, :, :]  # [1, 6, 128, 128]
        
        # Apply mask if needed
        if gt_mask_patch.dim() == 3:
            gt_mask_patch = gt_mask_patch.unsqueeze(0)
        if gt_mask_patch.shape[1] == 6:
            pred = pred * gt_mask_patch
            gt = gt * gt_mask_patch

        m = compute_metrics(pred, gt)

        for k in results:
            results[k].append(m[k])

    print("\n========== FAST VALIDATION RESULTS ==========")
    for k in results:
        print(f"{k}: {sum(results[k])/len(results[k]):.4f}")
    print("==============================================\n")

if __name__ == "__main__":
    main()
