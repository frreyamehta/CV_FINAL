import torch
import torch.nn as nn
from .swin_transformer import PatchEmbed, BasicLayer


class SwinSTFM(nn.Module):
    def __init__(self, img_size=128, patch_size=4, num_timesteps=3, in_chans=6, embed_dim=96):
        super(SwinSTFM, self).__init__()

        self.num_timesteps = num_timesteps
        self.in_chans = in_chans * num_timesteps  # 18 channels for 3 timesteps * 6 channels

        # Patch Embedding
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=self.in_chans,  # 18 channels
            embed_dim=embed_dim
        )

        # Coarse & Fine layers produce 5-level feature pyramids
        self.coarse_layer = BasicLayer(
            dim=embed_dim,
            input_resolution=(img_size // patch_size, img_size // patch_size),  # 32x32
            depth=2,
            num_heads=4,
            window_size=8,
            return_features=True  # return list of 5 features
        )

        self.fine_layer = BasicLayer(
            dim=embed_dim,
            input_resolution=(img_size // patch_size, img_size // patch_size),  # 32x32
            depth=2,
            num_heads=4,
            window_size=8,
            return_features=True
        )

        # FineUp for fusion and upsampling
        self.fine_up = FineUp(in_dim=embed_dim)

    def forward(self, c0, f0, c1):
        # c0, f0, c1 shape: [B, 6*num_timesteps, H, W] = [B, 18, 128, 128]
        # Debug prints commented out for faster training (uncomment if needed)
        # print(f"DEBUG SwinSTFM forward: c0.shape={c0.shape}, f0.shape={f0.shape}, c1.shape={c1.shape}")

        # Patch embedding
        c0_embed = self.patch_embed(c0)
        c1_embed = self.patch_embed(c1)
        f0_embed = self.patch_embed(f0)
        # print(f"DEBUG SwinSTFM: After patch_embed - c0_embed.shape={c0_embed.shape}, f0_embed.shape={f0_embed.shape}, c1_embed.shape={c1_embed.shape}")

        # Get multi-scale features
        coarse_fea0 = self.coarse_layer(c0_embed)  # list of 5 tensors
        coarse_fea1 = self.coarse_layer(c1_embed)
        fine_fea = self.fine_layer(f0_embed)
        # print(f"DEBUG SwinSTFM: After layers - len(coarse_fea0)={len(coarse_fea0)}, len(fine_fea)={len(fine_fea)}")
        # for i, fea in enumerate(coarse_fea0):
        #     print(f"DEBUG SwinSTFM: coarse_fea0[{i}].shape={fea.shape}")

        # Compute differences
        diff_fea1 = [coarse_fea1[i] - coarse_fea0[i] for i in range(len(coarse_fea0))]
        diff_fea0 = [fine_fea[i] - coarse_fea0[i] for i in range(len(coarse_fea0))]

        # Upsample and fuse
        output_fine = self.fine_up(diff_fea0, diff_fea1, fine_fea, coarse_fea1)
        # print(f"DEBUG SwinSTFM: output_fine.shape={output_fine.shape}")
        return output_fine


class FineUp(nn.Module):
    def __init__(self, in_dim=96):
        super(FineUp, self).__init__()

        # UpBlocks for 4 stages
        # Features at different levels have different dims:
        # Level 0: dim (96)
        # Level 1: dim*2 (192)
        # Level 2: dim*4 (384)
        # Level 3: dim*8 (768)
        # Level 4: dim*8 (768)
        self.up1 = FineUpBlock(in_dim * 8, in_dim * 4)  # from level 4 (768) to level 3 (384)
        self.up2 = FineUpBlock(in_dim * 4, in_dim * 2)  # from level 3 (384) to level 2 (192)
        self.up3 = FineUpBlock(in_dim * 2, in_dim)      # from level 2 (192) to level 1 (96)
        self.up4 = FineUpBlock(in_dim, in_dim)          # from level 1 (96) to level 0 (96)

        # Output conv: upsample from 32x32 to 128x128 (4x upsampling)
        # We need two 2x upsamplings: 32 -> 64 -> 128
        self.outc = nn.Sequential(
            # First 2x upsampling: 32x32 -> 64x64
            nn.Conv2d(in_dim, in_dim * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),  # [B, in_dim*4, 32, 32] -> [B, in_dim, 64, 64]
            # Second 2x upsampling: 64x64 -> 128x128
            nn.Conv2d(in_dim, in_dim * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),  # [B, in_dim*4, 64, 64] -> [B, in_dim, 128, 128]
            # Final conv to 6 channels
            nn.Conv2d(in_dim, 6, kernel_size=3, padding=1),
            nn.Tanh()
        )

    def forward(self, diff0_features, diff1_features, fine_features, coarse_features):
        # Assumes 5-level feature lists
        # Start from the deepest level (level 4)
        x = fine_features[4]  # [B, L4, dim*8] where L4 is smallest spatial size
        # Debug prints commented out for faster training
        # print(f"DEBUG FineUp: Starting with fine_features[4].shape={x.shape}")
        
        x = self.up1(fine_features[3], diff0_features[3], coarse_features[3], diff1_features[3], x)
        # print(f"DEBUG FineUp: After up1, x.shape={x.shape}")
        x = self.up2(fine_features[2], diff0_features[2], coarse_features[2], diff1_features[2], x)
        # print(f"DEBUG FineUp: After up2, x.shape={x.shape}")
        x = self.up3(fine_features[1], diff0_features[1], coarse_features[1], diff1_features[1], x)
        # print(f"DEBUG FineUp: After up3, x.shape={x.shape}")
        x = self.up4(fine_features[0], diff0_features[0], coarse_features[0], diff1_features[0], x)
        # print(f"DEBUG FineUp: After up4, x.shape={x.shape}")

        # Convert sequence to 2D feature map if needed
        if x.ndim == 3:  # [B, L, C]
            B, L, C = x.shape
            H = W = int(L ** 0.5)
            assert H * W == L, f"L={L} is not a perfect square"
            x = x.transpose(1, 2).view(B, C, H, W)
            # print(f"DEBUG FineUp: Reshaped to [B, C, H, W] = {x.shape}")

        output = self.outc(x)
        # print(f"DEBUG FineUp: Final output.shape={output.shape}")
        return output


class FineUpBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(FineUpBlock, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Upsample layer: upsamples spatial size by 2x
        # Input: [B, in_channels, H, W] -> Output: [B, in_channels, H*2, W*2]
        self.up = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2)  # [B, in_channels*4, H, W] -> [B, in_channels, H*2, W*2]
        )
        
        # Projection layer to match output channels
        self.proj = nn.Linear(in_channels, out_channels)
        
        # Dynamic projection layers (will be created as needed)
        self.channel_proj = None
        self.dynamic_projs = nn.ModuleDict()

    def forward(self, x_fine0, x_diff0, x_coarse0, x_diff1, x_fine1):
        # x_fine1: [B, L_prev, C_prev] - previous level feature (from deeper level, already upsampled)
        # x_fine0, x_diff0, x_coarse0, x_diff1: [B, L_curr, C_curr] - current level features
        
        # Debug prints commented out for faster training
        # print(f"DEBUG FineUpBlock: x_fine1.shape={x_fine1.shape}, x_fine0.shape={x_fine0.shape}")
        
        # Convert x_fine1 from [B, L, C] to [B, C, H, W] for upsampling
        if x_fine1.ndim == 3:
            B, L_prev, C_prev = x_fine1.shape
            H_prev = W_prev = int(L_prev ** 0.5)
            assert H_prev * W_prev == L_prev, f"x_fine1 L={L_prev} is not a perfect square"
            x_fine1_2d = x_fine1.transpose(1, 2).view(B, C_prev, H_prev, W_prev)
        else:
            x_fine1_2d = x_fine1
            B, C_prev, H_prev, W_prev = x_fine1_2d.shape
        
        # Ensure channel dimension matches in_channels
        if C_prev != self.in_channels:
            proj_key = f'proj_{C_prev}_to_{self.in_channels}'
            if proj_key not in self.dynamic_projs:
                self.dynamic_projs[proj_key] = nn.Conv2d(C_prev, self.in_channels, kernel_size=1).to(x_fine1_2d.device)
            x_fine1_2d = self.dynamic_projs[proj_key](x_fine1_2d)
        
        # Upsample spatial dimension by 2x
        x_up = self.up(x_fine1_2d)  # [B, in_channels, H_prev*2, W_prev*2]
        B_up, C_up, H_up, W_up = x_up.shape
        L_up = H_up * W_up
        # print(f"DEBUG FineUpBlock: After up, x_up.shape={x_up.shape}, L_up={L_up}")
        
        # Flatten to [B, L_up, in_channels]
        x_up_flat = x_up.flatten(2).transpose(1, 2)  # [B, L_up, in_channels]
        
        # Process current level features (x_fine0, x_diff0, x_coarse0, x_diff1)
        # They should be at the same spatial resolution as x_up_flat
        def reshape_to_match(x, target_L, target_C):
            if x.ndim == 3:
                B_x, L_x, C_x = x.shape
                if L_x != target_L:
                    # Reshape to 2D and interpolate
                    H_x = W_x = int(L_x ** 0.5)
                    if H_x * W_x == L_x:
                        x_2d = x.transpose(1, 2).view(B_x, C_x, H_x, W_x)
                        H_target = W_target = int(target_L ** 0.5)
                        x_2d = nn.functional.interpolate(x_2d, size=(H_target, W_target), mode='bilinear', align_corners=False)
                        x = x_2d.flatten(2).transpose(1, 2)
                    else:
                        # Fallback: pad or truncate
                        if L_x < target_L:
                            pad = torch.zeros(B_x, target_L - L_x, C_x, device=x.device, dtype=x.dtype)
                            x = torch.cat([x, pad], dim=1)
                        else:
                            x = x[:, :target_L, :]
                
                # Project channels if needed
                if C_x != target_C:
                    proj_key = f'linear_{C_x}_to_{target_C}'
                    if proj_key not in self.dynamic_projs:
                        self.dynamic_projs[proj_key] = nn.Linear(C_x, target_C).to(x.device)
                    x = self.dynamic_projs[proj_key](x)
            return x
        
        # Ensure all features match spatial and channel dimensions
        x_fine0_proc = reshape_to_match(x_fine0, L_up, self.in_channels)
        x_diff0_proc = reshape_to_match(x_diff0, L_up, self.in_channels)
        x_coarse0_proc = reshape_to_match(x_coarse0, L_up, self.in_channels)
        x_diff1_proc = reshape_to_match(x_diff1, L_up, self.in_channels)
        
        # print(f"DEBUG FineUpBlock: After reshape - x_fine0_proc.shape={x_fine0_proc.shape}, x_up_flat.shape={x_up_flat.shape}")
        
        # Fusion: combine upsampled feature with current level features
        x_fused = x_up_flat + x_fine0_proc + x_diff0_proc + x_coarse0_proc
        # print(f"DEBUG FineUpBlock: x_fused.shape={x_fused.shape}, expected out_channels={self.out_channels}")
        
        # Project to output channels
        x_proj = self.proj(x_fused)  # [B, L_up, out_channels]
        # print(f"DEBUG FineUpBlock: Final x_proj.shape={x_proj.shape}")
        return x_proj
