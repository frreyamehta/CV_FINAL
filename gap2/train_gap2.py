import os
import random
import argparse
import numpy as np
from tqdm import tqdm
from timeit import default_timer as timer
from sewar import rmse, ssim, sam, psnr

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from datasets import PatchSet
from models import SwinSTFM
from loss import GeneratorLoss
from utils import AverageMeter


def uiqi(im1, im2, block_size=64, return_map=False):
    if len(im1.shape) == 3:
        return np.array([uiqi(im1[:, :, i], im2[:, :, i], block_size, return_map=return_map)
                         for i in range(im1.shape[2])])
    delta_x = np.std(im1, ddof=1)
    delta_y = np.std(im2, ddof=1)
    delta_xy = np.sum((im1 - np.mean(im1)) * (im2 - np.mean(im2))) / (im1.shape[0] * im1.shape[1] - 1)
    mu_x = np.mean(im1)
    mu_y = np.mean(im2)
    q1 = delta_xy / (delta_x * delta_y)
    q2 = 2 * mu_x * mu_y / (mu_x ** 2 + mu_y ** 2)
    q3 = 2 * delta_x * delta_y / (delta_x ** 2 + delta_y ** 2)
    q = q1 * q2 * q3
    return q


def test(opt, model, test_dates, IMAGE_SIZE, PATCH_SIZE, device):
    model.eval()
    final_ssim = 0.0

    test_set = PatchSet(opt.train_dir, test_dates, IMAGE_SIZE, PATCH_SIZE)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0)

    for temporal_patch, gt_mask in tqdm(test_loader):
        # Ensure tensor
        if isinstance(temporal_patch, (list, tuple)):
            temporal_patch = temporal_patch[0]
        if isinstance(gt_mask, (list, tuple)):
            gt_mask = gt_mask[0]

        temporal_patch = temporal_patch.to(device)
        gt_mask = gt_mask.float().to(device)

        # Handle dimension issues: DataLoader may add extra dimensions
        # Expected: [B, C, H, W] = [B, 18, 128, 128]
        if temporal_patch.dim() == 5:
            # If [B, 1, C, H, W], squeeze dimension 1
            if temporal_patch.shape[1] == 1:
                temporal_patch = temporal_patch.squeeze(1)
            else:
                # If [1, B, C, H, W] or other, squeeze first dimension
                temporal_patch = temporal_patch.squeeze(0)
        elif temporal_patch.dim() == 3:
            # If [C, H, W], add batch dimension
            temporal_patch = temporal_patch.unsqueeze(0)
        
        # Ensure gt_mask is also properly shaped
        if gt_mask.dim() == 5:
            if gt_mask.shape[1] == 1:
                gt_mask = gt_mask.squeeze(1)
            else:
                gt_mask = gt_mask.squeeze(0)
        elif gt_mask.dim() == 3:
            gt_mask = gt_mask.unsqueeze(0)

        # Split temporal patch into 3 timesteps (each 6 channels)
        # temporal_patch: [B, 18, H, W] = [B, 3*6, H, W]
        # c0: first timestep, f0: middle timestep, c1: last timestep
        # But model expects [B, 18, H, W] for each input (all timesteps concatenated)
        # So we pass the full temporal_patch for each branch
        # Alternatively, if model expects individual timesteps, we'd split:
        # c0 = temporal_patch[:, 0:6, :, :]
        # f0 = temporal_patch[:, 6:12, :, :]
        # c1 = temporal_patch[:, 12:18, :, :]
        # But based on PatchEmbed expecting 18 channels, we pass full patch
        with torch.no_grad():
            predict_fine = model(temporal_patch, temporal_patch, temporal_patch)

        output_np = ((predict_fine.squeeze().cpu().numpy() + 1) * 0.5)
        gt_np = (temporal_patch[0, :6, :, :].cpu().numpy() * 0.5 + 0.5)

        cur_result = {'rmse': [], 'ssim': [], 'cc': [], 'uiqi': [], 'ergas': 0}

        for i in range(6):
            cur_result['rmse'].append(rmse(gt_np[i], output_np[i]))
            cur_result['ssim'].append(ssim(gt_np[i], output_np[i], MAX=1.0)[0])
            cur_result['uiqi'].append(uiqi(gt_np[i], output_np[i]))
            cur_cc = np.sum((gt_np[i] - np.mean(gt_np[i])) *
                            (output_np[i] - np.mean(output_np[i]))) / \
                     np.sqrt((np.sum(np.square(gt_np[i] - np.mean(gt_np[i])))) *
                             np.sum(np.square(output_np[i] - np.mean(output_np[i]))) + 1e-100)
            cur_result['cc'].append(cur_cc)
            cur_result['ergas'] += rmse(gt_np[i], output_np[i]) ** 2 / (np.mean(gt_np[i]) ** 2 + 1e-100)

        cur_result['ergas'] = np.sqrt(cur_result['ergas'] / 6.) * 6
        cur_result['psnr'] = psnr(gt_np, output_np, MAX=1.0)
        cur_im = gt_np * 10000.
        cur_predict = output_np * 10000.
        cur_result['sam'] = sam(cur_im.transpose(1, 2, 0), cur_predict.transpose(1, 2, 0)) * 180 / np.pi

        print('Test metrics | RMSE: %.4f SSIM: %.4f UIQI: %.4f CC: %.4f ERGAS: %.4f SAM: %.4f PSNR: %.4f' % (
            np.mean(np.array(cur_result['rmse'])),
            np.mean(np.array(cur_result['ssim'])),
            np.mean(np.array(cur_result['uiqi'])),
            np.mean(np.array(cur_result['cc'])),
            cur_result['ergas'],
            cur_result['sam'],
            cur_result['psnr']
        ))

        final_ssim = np.mean(np.array(cur_result['ssim']))

    return final_ssim


def train(opt, train_dates, test_dates, IMAGE_SIZE, PATCH_SIZE):
    train_set = PatchSet(opt.train_dir, train_dates, IMAGE_SIZE, PATCH_SIZE)
    # Optimize: Increase batch size and num_workers for faster training
    batch_size = getattr(opt, 'batch_size', 4)  # Default 4, can be increased if GPU memory allows
    train_loader = DataLoader(dataset=train_set, num_workers=2, batch_size=batch_size, shuffle=True, pin_memory=True)

    model = SwinSTFM()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    cri_pix = GeneratorLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=0)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

    best_ssim = 0.0
    best_epoch = -1
    save_dir = '/Users/sharo2/Downloads/LGC/experiment_best'
    os.makedirs(save_dir, exist_ok=True)

    for epoch in tqdm(range(opt.num_epochs)):
        model.train()
        g_loss, batch_time = AverageMeter(), AverageMeter()

        for temporal_patch, gt_mask in tqdm(train_loader):
            if isinstance(temporal_patch, (list, tuple)):
                temporal_patch = temporal_patch[0]
            if isinstance(gt_mask, (list, tuple)):
                gt_mask = gt_mask[0]

            temporal_patch = temporal_patch.to(device)
            gt_mask = gt_mask.float().to(device)

            t_start = timer()

            # Handle dimension issues: DataLoader may add extra dimensions
            # Expected: [B, C, H, W] = [B, 18, 128, 128]
            if temporal_patch.dim() == 5:
                # If [B, 1, C, H, W], squeeze dimension 1
                if temporal_patch.shape[1] == 1:
                    temporal_patch = temporal_patch.squeeze(1)
                else:
                    # If [1, B, C, H, W] or other, squeeze first dimension
                    temporal_patch = temporal_patch.squeeze(0)
            elif temporal_patch.dim() == 3:
                # If [C, H, W], add batch dimension
                temporal_patch = temporal_patch.unsqueeze(0)
            
            # Ensure gt_mask is also properly shaped
            if gt_mask.dim() == 5:
                if gt_mask.shape[1] == 1:
                    gt_mask = gt_mask.squeeze(1)
                else:
                    gt_mask = gt_mask.squeeze(0)
            elif gt_mask.dim() == 3:
                gt_mask = gt_mask.unsqueeze(0)

            # Removed debug prints for faster training (uncomment if needed for debugging)
            # print("DEBUG: temporal_patch shape before model:", temporal_patch.shape)

            # Pass full 18-channel tensor for each branch
            # The model's PatchEmbed expects 18 channels (3 timesteps * 6 channels)
            predict_fine = model(temporal_patch, temporal_patch, temporal_patch)

            # Ensure shapes match for loss computation
            # predict_fine: [B, 6, H, W], gt_mask: [B, 6, H, W], temporal_patch[:, :6, :, :]: [B, 6, H, W]
            # Removed debug print for faster training
            
            # Ensure all tensors are exactly 4D [B, C, H, W]
            # Remove extra batch dimensions if present
            while predict_fine.dim() > 4:
                predict_fine = predict_fine.squeeze(0)
            while gt_mask.dim() > 4:
                gt_mask = gt_mask.squeeze(0)
            
            target = temporal_patch[:, :6, :, :]
            while target.dim() > 4:
                target = target.squeeze(0)
            
            # Add batch dimension if missing (shouldn't happen, but just in case)
            if predict_fine.dim() == 3:
                predict_fine = predict_fine.unsqueeze(0)
            if gt_mask.dim() == 3:
                gt_mask = gt_mask.unsqueeze(0)
            if target.dim() == 3:
                target = target.unsqueeze(0)

            optimizer.zero_grad()
            l_total = cri_pix(predict_fine * gt_mask, target * gt_mask, is_ds=False)
            l_total.backward()
            optimizer.step()
            t_end = timer()

            g_loss.update(l_total.cpu().item())
            batch_time.update(round(t_end - t_start, 4))

        print('[%d/%d] G-Loss: %.4f Batch_Time: %.4f' % (
            epoch + 1, opt.num_epochs, g_loss.avg, batch_time.avg))

        final_ssim = test(opt, model, test_dates, IMAGE_SIZE, PATCH_SIZE, device)
        scheduler.step(final_ssim)

        if final_ssim > best_ssim:
            best_ssim = final_ssim
            best_epoch = epoch
            torch.save(model.state_dict(), os.path.join(save_dir, 'epoch_best.pth'))

        torch.save(model.state_dict(), os.path.join(save_dir, f'epoch_{epoch + 1}.pth'))
        print('Best Epoch: %d | SSIM: %.4f' % (best_epoch + 1, best_ssim))
        print('------------------')


def main():
    random.seed(2021)
    np.random.seed(2021)
    torch.manual_seed(2021)
    torch.cuda.manual_seed_all(2021)
    torch.backends.cudnn.deterministic = True

    parser = argparse.ArgumentParser(description='Train Swin Temporal SR Models')
    parser.add_argument('--image_size', nargs=2, type=int, default=[256, 256], help='image size (H, W)')
    parser.add_argument('--patch_size', default=128, type=int, help='training patch size')
    parser.add_argument('--num_epochs', default=1, type=int, help='number of epochs')
    parser.add_argument('--batch_size', default=4, type=int, help='batch size (increase for faster training if GPU memory allows)')
    parser.add_argument('--root_dir', default='/Users/sharo2/Downloads/LGC/data/LGC', help='dataset root')
    parser.add_argument('--train_dir', default='/Users/sharo2/Downloads/LGC/LGC_Train', help='training folder')

    opt = parser.parse_args()
    IMAGE_SIZE = opt.image_size
    PATCH_SIZE = opt.patch_size

    npz_files = sorted([
        os.path.join(opt.train_dir, f)
        for f in os.listdir(opt.train_dir)
        if f.endswith('.npz')
    ])

    split = int(len(npz_files) * 0.8)
    train_dates = npz_files[:split]
    test_dates = npz_files[split:]

    train(opt, train_dates, test_dates, IMAGE_SIZE, PATCH_SIZE)


if __name__ == '__main__':
    main()
