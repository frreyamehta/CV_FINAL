import numpy as np

def rmse_np(gt, pred):
    return np.sqrt(np.mean((gt - pred) ** 2))

def r2_np(gt, pred):
    ss_res = np.sum((gt - pred) ** 2)
    ss_tot = np.sum((gt - np.mean(gt)) ** 2)
    return 1 - ss_res / (ss_tot + 1e-12)

def psnr_np(gt, pred):
    mse = np.mean((gt - pred) ** 2)
    return 20 * np.log10(1.0 / (np.sqrt(mse) + 1e-12))

def ergas_np(gt, pred):
    rmse_val = rmse_np(gt, pred)
    mean_gt = np.mean(gt)
    return (rmse_val / (mean_gt + 1e-12)) * 100

def sam_np(gt, pred):
    gt_vec = gt.reshape(gt.shape[0], -1)
    pred_vec = pred.reshape(pred.shape[0], -1)

    dot = np.sum(gt_vec * pred_vec, axis=0)
    norm_gt = np.sqrt(np.sum(gt_vec**2, axis=0))
    norm_pred = np.sqrt(np.sum(pred_vec**2, axis=0))

    angle = np.arccos(np.clip(dot / (norm_gt * norm_pred + 1e-12), -1, 1))
    return np.degrees(np.mean(angle))

def cc_np(gt, pred):
    return np.corrcoef(gt.flatten(), pred.flatten())[0, 1]

def ssim_np(img1, img2):
    mu1 = np.mean(img1)
    mu2 = np.mean(img2)
    sigma1 = np.var(img1)
    sigma2 = np.var(img2)
    sigma12 = np.mean((img1 - mu1) * (img2 - mu2))

    C1 = (0.01)**2
    C2 = (0.03)**2

    return ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1**2 + mu2**2 + C1) * (sigma1 + sigma2 + C2)
    )

def compute_metrics(pred_t, gt_t):
    """Input: PyTorch tensors (1,C,H,W); Output: dict of floats."""
    pred = pred_t.squeeze(0).cpu().numpy()
    gt = gt_t.squeeze(0).cpu().numpy()

    C = pred.shape[0]

    RMSE = np.mean([rmse_np(gt[c], pred[c]) for c in range(C)])
    SSIM = np.mean([ssim_np(gt[c], pred[c]) for c in range(C)])
    PSNR = np.mean([psnr_np(gt[c], pred[c]) for c in range(C)])
    ERGAS = np.mean([ergas_np(gt[c], pred[c]) for c in range(C)])
    CC = np.mean([cc_np(gt[c], pred[c]) for c in range(C)])

    SAM = sam_np(gt, pred)

    return {
        "RMSE": RMSE,
        "SSIM": SSIM,
        "PSNR": PSNR,
        "ERGAS": ERGAS,
        "CC": CC,
        "SAM": SAM
    }
