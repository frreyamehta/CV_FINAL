import os
import cv2
import math
import numpy as np
from enum import Enum, auto, unique

import torch
from torch.utils.data import Dataset


def get_pair_path(root_dir, target_dir_name, ref_dir_name):
<<<<<<< HEAD
    paths = [None, None, None, None]
    target_dir = root_dir + '/' + target_dir_name
    for filename in os.listdir(target_dir):
=======
    def sorted_files(dir_path):
        return sorted([f for f in os.listdir(dir_path) if f.endswith('.npz')],
                      key=lambda x: int(x.split('_')[1]))  # assuming filenames like 'MOD_347.npz'

    paths = [None, None, None, None]
    target_dir = os.path.join(root_dir, target_dir_name)
    files = sorted_files(target_dir)
    for filename in files:
>>>>>>> 91f5f97 (My code)
        if filename[:3] == 'MOD':
            paths[0] = os.path.join(target_dir, filename)
        else:
            paths[1] = os.path.join(target_dir, filename)

<<<<<<< HEAD
    target_dir = root_dir + '/' + ref_dir_name
    for filename in os.listdir(target_dir):
        if filename[:3] == 'MOD':
            paths[2] = os.path.join(target_dir, filename)
        else:
            paths[3] = os.path.join(target_dir, filename)

    return paths


=======
    ref_dir = os.path.join(root_dir, ref_dir_name)
    files = sorted_files(ref_dir)
    for filename in files:
        if filename[:3] == 'MOD':
            paths[2] = os.path.join(ref_dir, filename)
        else:
            paths[3] = os.path.join(ref_dir, filename)

    return paths

>>>>>>> 91f5f97 (My code)
def load_image_pair(root_dir, target_dir_name, ref_dir_name):
    paths = get_pair_path(root_dir, target_dir_name, ref_dir_name)
    images = []
    for p in paths:
        im = np.load(p)
        images.append(im)

    return images


def transform_image(image, flip_num, rotate_num0, rotate_num):
    image_mask = np.ones(image.shape)
    negtive_mask = np.where(image < 0)
    inf_mask = np.where(image > 10000.)

    image_mask[negtive_mask] = 0.0
    image_mask[inf_mask] = 0.0
    image[negtive_mask] = 0.0
    image[inf_mask] = 10000.0
    image = image.astype(np.float32)

    if flip_num == 1:
        image = image[:, :, ::-1]

    C, H, W = image.shape
    if rotate_num0 == 1:
        # -90
        if rotate_num == 2:
            image = image.transpose(0, 2, 1)[::-1, :]
        # 90
        elif rotate_num == 1:
            image = image.transpose(0, 2, 1)[:, ::-1]
        # 180
        else:
            image = image.reshape(C, H * W)[:, ::-1].reshape(C, H, W)

    image = torch.from_numpy(image.copy())
    image_mask = torch.from_numpy(image_mask)

    image.mul_(0.0001)
    image = image * 2 - 1
    return image, image_mask


# Data Augment, flip、rotate
class PatchSet(Dataset):
<<<<<<< HEAD
    def __init__(self, root_dir, image_dates, image_size, patch_size):
        super(PatchSet, self).__init__()
        self.root_dir = root_dir
        self.image_dates = image_dates
        self.image_size = image_size
        self.patch_size = patch_size
=======
    def __init__(self, root_dir, image_dates, image_size, patch_size, num_timesteps=3, channels_per_image=6):
        super(PatchSet, self).__init__()
        self.root_dir = root_dir
        self.image_dates = sorted(image_dates)
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_timesteps = num_timesteps
        self.channels_per_image = channels_per_image

        # List all .npz files in the folder
        self.files = sorted([f for f in os.listdir(root_dir) if f.endswith('.npz')])
>>>>>>> 91f5f97 (My code)

        PATCH_STRIDE = self.patch_size // 2
        end_h = (self.image_size[0] - PATCH_STRIDE) // PATCH_STRIDE * PATCH_STRIDE
        end_w = (self.image_size[1] - PATCH_STRIDE) // PATCH_STRIDE * PATCH_STRIDE
<<<<<<< HEAD
        h_index_list = [i for i in range(0, end_h, PATCH_STRIDE)]
        w_index_list = [i for i in range(0, end_w, PATCH_STRIDE)]
        if (self.image_size[0] - PATCH_STRIDE) % PATCH_STRIDE != 0:
            h_index_list.append(self.image_size[0] - self.patch_size)
        if (self.image_size[1] - PATCH_STRIDE) % PATCH_STRIDE != 0:
            w_index_list.append(self.image_size[1] - self.patch_size)

        self.total_index = len(self.image_dates) * len(h_index_list) * len(w_index_list)

    def __getitem__(self, item):
        images = []

        im = np.load(os.path.join(self.root_dir, str(item) + '.npy'), allow_pickle=True)
        for i in range(4):
            images.append(im[i * 6: i * 6 + 6, :, :])
        patches = [None] * len(images)
        masks = [None] * len(images)

        flip_num = np.random.choice(2)
        rotate_num0 = np.random.choice(2)
        rotate_num = np.random.choice(3)
        for i in range(len(patches)):
            im = images[i]
            im, im_mask = transform_image(im, flip_num, rotate_num0, rotate_num)
            patches[i] = im
            masks[i] = im_mask

        gt_mask = masks[0] * masks[1] * masks[2] * masks[3]

        return patches[0], patches[1], patches[2], patches[3], gt_mask

    def __len__(self):
        return self.total_index
=======
        self.h_index_list = [i for i in range(0, end_h, PATCH_STRIDE)]
        self.w_index_list = [i for i in range(0, end_w, PATCH_STRIDE)]
        if (self.image_size[0] - PATCH_STRIDE) % PATCH_STRIDE != 0:
            self.h_index_list.append(self.image_size[0] - self.patch_size)
        if (self.image_size[1] - PATCH_STRIDE) % PATCH_STRIDE != 0:
            self.w_index_list.append(self.image_size[1] - self.patch_size)

        self.total_index = len(self.files) * len(self.h_index_list) * len(self.w_index_list)

    def __getitem__(self, item):
        file_idx = item % len(self.files)
        patch_idx = item // len(self.files)
        h_idx = self.h_index_list[patch_idx % len(self.h_index_list)]
        w_idx = self.w_index_list[patch_idx // len(self.h_index_list)]

        temporal_patches = []
        temporal_masks = []

        # Only use the first num_timesteps dates
        for date_path in self.image_dates[:self.num_timesteps]:
            im_file = np.load(date_path)
            im = list(im_file.values())[0]  # get first array in the .npz

            # Take first `channels_per_image` channels
            patch = im[:self.channels_per_image, h_idx:h_idx+self.patch_size, w_idx:w_idx+self.patch_size]
            if patch.shape[0] < self.channels_per_image:
                pad = np.zeros((self.channels_per_image - patch.shape[0], patch.shape[1], patch.shape[2]), dtype=patch.dtype)
                patch = np.concatenate([patch, pad], axis=0)

            patch, patch_mask = transform_image(patch, flip_num=0, rotate_num0=0, rotate_num=0)
            temporal_patches.append(patch)
            temporal_masks.append(patch_mask)

        # Stack timesteps -> [T, C, H, W] -> reshape to [T*C, H, W] (no batch dim, DataLoader will add it)
        temporal_patch = torch.stack(temporal_patches, dim=0).view(self.num_timesteps * self.channels_per_image, self.patch_size, self.patch_size)

        # Combine masks
        gt_mask = temporal_masks[0]
        for m in temporal_masks[1:]:
            gt_mask = gt_mask * m
        # No need to add batch dim, DataLoader will handle it

        return temporal_patch, gt_mask

    def __len__(self):
        return self.total_index

>>>>>>> 91f5f97 (My code)
