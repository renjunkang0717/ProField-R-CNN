# Remove features like entropy and mutual information from the neural network,
# and reduce the number of neural network layers to 2 to lower its receptive field

import torch
import torch.nn.functional as F
import copy
import torch.nn as nn
import os
import numpy as np
from pyexpat import features

roi_size = 16
num_classes = 8
n_conv_layers = 2
channel_conv_layers = 16

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class OneDimensionalROIPooling(nn.Module):
    def __init__(self, output_size, in_channels, proj_channels=None):
        super(OneDimensionalROIPooling, self).__init__()
        self.output_size = output_size
        self.in_channels = in_channels
        self.proj_channels = proj_channels or output_size  # Projection channels

        # Adaptive pooling: fixed length
        self.adaptive_pool = nn.AdaptiveMaxPool1d(output_size)

        # 1x1 convolution: reduce channels from C to proj_channels
        self.conv1x1 = nn.Conv1d(in_channels, self.proj_channels, kernel_size=1)

        # Optional: add global average pooling to output_size
        self.final_pool = nn.AdaptiveAvgPool1d(output_size)  # or MaxPool

    def forward(self, features, can_boxes, mask=None):
        """
        Args:
            features: [B, C, L]
            can_boxes: [B, N, 2], [start, end]
            mask: [B, L], optional, 1 indicates valid, 0 indicates padding

        Returns:
            pooled_features: [B, N, output_size]
        """
        B, C, L = features.size()
        N = can_boxes.size(1)
        device = features.device

        # If mask is provided, ensure correct shape
        if mask is not None:
            assert mask.shape == (B, L), f"Mask shape should be (B, L), got {mask.shape}"
            mask = mask.unsqueeze(1)  # -> (B, 1, L), convenient for later operations

        can_boxes = can_boxes.long()
        starts = can_boxes[:, :, 0]  # (B, N)
        ends = can_boxes[:, :, 1]  # (B, N)

        pooled_list = []

        for b in range(B):
            feat_b = features[b:b + 1]  # (1, C, L)
            mask_b = mask[b:b + 1] if mask is not None else None  # (1, 1, L) or None
            batch_rois = []

            for n in range(N):
                start = starts[b, n].item()
                end = ends[b, n].item()

                # Boundary check
                start = max(0, start)
                end = min(L, end)

                if start >= end:
                    # Invalid can_boxes
                    roi_final = torch.zeros(self.output_size, device=device)
                else:
                    # Extract ROI features
                    roi_feat = feat_b[:, :, start:end]  # (1, C, roi_len)

                    # === Key: check whether ROI is within valid region ===
                    if mask is not None:
                        roi_mask = mask_b[:, :, start:end]  # (1, 1, roi_len)
                        if roi_mask.sum().item() == 0:
                            # Entire ROI is padding
                            roi_final = torch.zeros(self.output_size, device=device)
                        else:
                            # Keep only valid time steps (optional: weighted pooling)
                            # For example: weight by mask
                            roi_feat = roi_feat * roi_mask  # mask out invalid positions
                    else:
                        roi_mask = None

                    # 1. Adaptive pooling
                    roi_pooled = self.adaptive_pool(roi_feat)  # (1, C, output_size)

                    # 2. 1x1 convolution for channel reduction
                    roi_proj = self.conv1x1(roi_pooled)  # (1, P, output_size)

                    # 3. Pool along time dimension: mean or max
                    # Using mask weighting is more robust (if mask exists)
                    if mask is not None and roi_mask is not None:
                        roi_mask_pooled = F.interpolate(roi_mask.float(), size=self.output_size, mode='nearest')
                        roi_mask_pooled = roi_mask_pooled.squeeze(1)  # (1, S)
                        # Weighted average
                        roi_proj = roi_proj * roi_mask_pooled.unsqueeze(1)  # (1, P, S)
                        roi_final = (roi_proj.sum(dim=2) + 1e-8) / (roi_mask_pooled.sum(dim=1) + 1e-8)  # (1, P)
                    else:
                        roi_final = roi_proj.mean(dim=2)  # (1, P)

                    # 4. Project to output_size dimension
                    if roi_final.size(1) != self.output_size:
                        if not hasattr(self, 'fc'):
                            self.fc = nn.Linear(roi_final.size(1), self.output_size).to(device)
                        roi_final = self.fc(roi_final)  # (1, output_size)

                    roi_final = roi_final.squeeze(0)  # (output_size,)

                batch_rois.append(roi_final)

            pooled_list.append(torch.stack(batch_rois))  # (N, output_size)

        result = torch.stack(pooled_list)  # (B, N, output_size)
        return result


class Simple1DCNN(nn.Module):
    def __init__(self, in_channels, n_conv_layers, channel_conv_layers, kernel_size=3):
        """
        General 1D convolutional network, supporting arbitrary number of layers and channels,
        using downsampling + upsampling to keep input and output length the same.

        Args:
            in_channels (int): Number of input channels
            out_channels (int): Final output channel dimension (last layer maps to this dimension)
            n_conv_layers (int): Number of convolutional blocks (each block: Conv1d + ReLU + MaxPool + Upsample)
            channel_conv_layers (int): Number of channels in each intermediate convolutional layer (uniform)
            kernel_size (int): Kernel size, default 3 (adjustable)
        """
        super(Simple1DCNN, self).__init__()

        self.in_channels = in_channels
        self.n_conv_layers = n_conv_layers
        self.channel_conv_layers = channel_conv_layers
        self.kernel_size = kernel_size
        self.padding = (kernel_size - 1) // 2  # Ensure length unchanged after conv (when stride=1)

        # Activation function and pooling/upsampling
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True)
        self.up_sample = nn.Upsample(scale_factor=2, mode='nearest')

        # Build convolutional layer sequence
        layers = []

        # First layer: from in_channels to channel_conv_layers
        layers.append(
            nn.Conv1d(in_channels=in_channels,
                      out_channels=channel_conv_layers,
                      kernel_size=kernel_size,
                      stride=1,
                      padding=self.padding)
        )

        # Middle layers (n_conv_layers - 1 layers): channel_conv_layers -> channel_conv_layers
        for _ in range(n_conv_layers - 1):
            layers.append(
                nn.Conv1d(in_channels=channel_conv_layers,
                          out_channels=channel_conv_layers,
                          kernel_size=kernel_size,
                          stride=1,
                          padding=self.padding)
            )

        self.conv_layers = nn.ModuleList(layers)

        # Final output layer: map last layer features to out_channels dimension
        self.final_conv = nn.Conv1d(in_channels=channel_conv_layers,
                                    out_channels=channel_conv_layers,
                                    kernel_size=1)  # Use 1x1 convolution to adjust channels

    def forward(self, x, mask=None):
        """
        Args:
            x: Input tensor (B, C_in, L)
            mask: Mask tensor (B, L) or (B, 1, L), optional
        Returns:
            x: Output tensor (B, C_out, L)
            mask: Processed mask (B, L), if mask was provided
        """
        B, C_in, L = x.shape

        # === Preprocess mask ===
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(1)  # (B, L) -> (B, 1, L)
            elif mask.dim() == 3:
                pass
            else:
                raise ValueError(f"Mask shape should be (B, L) or (B, 1, L), got {mask.shape}")

        # === Process each layer: each conv_layer followed by ReLU -> Pool -> Upsample ===
        for conv in self.conv_layers:
            x = conv(x)
            x = self.relu(x)
            # Downsample
            length_before_pool = x.size(-1)
            x = self.pool(x)
            # Upsample to restore original length
            x = self.up_sample(x)
            # If length is odd, Upsample may not fully restore; manually crop or pad
            if x.size(-1) != length_before_pool:
                x = x[:, :, :length_before_pool]  # Truncate to original length

            # Synchronously process mask
            if mask is not None:
                mask_len_before = mask.size(-1)
                mask = self.pool(mask)
                mask = self.up_sample(mask)
                if mask.size(-1) != mask_len_before:
                    mask = mask[:, :, :mask_len_before]

        # === Final channel adjustment ===
        x = self.final_conv(x)  # Adjust to out_channels

        # === Postprocess mask ===
        if mask is not None:
            mask = mask.squeeze(1)  # (B, 1, L) -> (B, L)

        # Return
        if mask is not None:
            return x, mask
        else:
            return x


class FasterRCNNWith1D(nn.Module):
    def __init__(self,num_classes=num_classes, backbone_out_channels=channel_conv_layers, roi_size=roi_size, use_regression_head=True):
        super(FasterRCNNWith1D, self).__init__()

        self.roi_size = roi_size
        self.num_classes = num_classes
        self.use_regression_head = use_regression_head

        # Use custom 1D convolutional network as backbone
        self.backbone = Simple1DCNN(in_channels=1, n_conv_layers=n_conv_layers, channel_conv_layers = channel_conv_layers)

        # ROI Pooling
        self.roi_pooling = OneDimensionalROIPooling(output_size = roi_size,  in_channels=backbone_out_channels + 3)

        # Classifier: input is flattened features, output is number of classes
        self.classifier = nn.Sequential(
            nn.Linear(self.roi_size, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

        # Existence head: input is flattened features, output is 1
        self.existence_head = nn.Sequential(
            nn.Linear(self.roi_size, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Custom weight initialization"""
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.BatchNorm1d):
            nn.init.constant_(module.weight, 1)
            nn.init.constant_(module.bias, 0)

    def forward(self, input_data, targets=None):

        # targets = {
        #     'labels': labels_tensor,  # [batch_size, data_len]
        #     'can_boxes_class_labels': can_boxes_class_labels,  # [batch_size, num_boxes, num_class]
        #     'can_boxes_labels': can_boxes_labels,  # [batch_size, num_can_boxes]
        #     'can_boxes': can_boxes  # [batch_size, num_can_boxes, 2]
        #     'mask': mask # [batch_size, data_len]
        #     data_len = batch['data_len']
        # }
        num_classes = 8

        data_len = targets['data_len']
        mask = targets['mask']
        can_boxes_class_labels = targets['can_boxes_class_labels']
        can_boxes_labels  = targets['can_boxes_labels'].float()
        can_boxes = targets['can_boxes']
        data_features = targets['features']

        # --- Data preprocessing ---
        input_data_reshaped = input_data.unsqueeze(1)
        # Feature extraction network, input: (batch_size, channels=1, data_len), output: (batch_size, out_channels=16, data_len)

        # --- Feature extraction ---
        backbone_output,backbone_mask = self.backbone(input_data_reshaped, mask)
        backbone_output_features = torch.cat([backbone_output, data_features], dim = 1)

        # --- ROI Pooling ---
        # pooled_features (Tensor): pooled features, shape [batch_size, num_can_boxes, roi_size]
        pooled_features = self.roi_pooling(backbone_output_features, can_boxes, backbone_mask)
        # To use Linear layer, reshape to [batch_size * num_can_boxes, roi_size]
        B, N, S = pooled_features.shape
        pooled_flat  = pooled_features.view(-1, S)

        # --- Existence prediction ---
        existence_logits = self.existence_head(pooled_flat).view(B, N)  # (B, N)
        existence_probs = torch.sigmoid(existence_logits)  # (B, N)

        # --- Prediction head ---
        class_logits_flat = self.classifier(pooled_flat) # (B, N)
        class_logits = class_logits_flat.view(B, N, num_classes)

        pos_weight = torch.tensor([4.0], device=input_data.device)
        existence_loss = F.binary_cross_entropy_with_logits(
            existence_logits, can_boxes_labels, pos_weight=pos_weight
        )

        # 2. Soft Coverage Loss (differentiable!)
        continuous_loss  = self._compute_continuous_non_overlapping_loss(
            can_boxes, existence_probs, data_len
        )

        # 3. Soft Classification Loss
        # ================================
        classification_loss = self._compute_soft_classification_loss(
            class_logits,
            can_boxes_class_labels,
            existence_probs  # as soft weights
        )

        if self.training:
            # --- Total loss ---
            total_loss = (
                    1.0 * existence_loss +
                    1.0 * classification_loss +
                    0.5 * continuous_loss
            )

            return {
            'total_loss': total_loss,
            'existence_loss': existence_loss,
            'classification_loss': classification_loss,
            'continuous_loss': continuous_loss
            }

        else:

            predicted_labels = torch.argmax(class_logits, dim=-1)

            return{
            'existence_probs': existence_probs,
            'predicted_labels': predicted_labels,
            }

    def _compute_continuous_non_overlapping_loss(self, can_boxes, existence_probs, data_len_list):
        B, N = can_boxes.shape[:2]
        device = can_boxes.device
        total_loss = 0.0
        count = 0

        if isinstance(data_len_list, torch.Tensor):
            data_len_list = data_len_list.tolist()

        for b in range(B):
            L = data_len_list[b]
            if L <= 1:
                continue

            boxes = can_boxes[b]
            scores = existence_probs[b]

            # Filter low confidence
            valid_mask = scores > 0.05
            if valid_mask.sum() < 2:
                continue

            valid_boxes = boxes[valid_mask]
            valid_scores = scores[valid_mask]

            sorted_indices = torch.argsort(valid_boxes[:, 0])
            sorted_boxes = valid_boxes[sorted_indices]
            sorted_scores = valid_scores[sorted_indices]

            if len(sorted_boxes) < 2:
                continue

            # ✅ Normalize to [0,1]
            norm_boxes = sorted_boxes / L  # (K, 2)
            end_i = norm_boxes[:-1, 1]
            start_i1 = norm_boxes[1:, 0]

            # ✅ Compute gap and overlap (relative lengths)
            gap_loss = F.relu(start_i1 - end_i)
            overlap_loss = F.relu(end_i - start_i1)

            # ✅ Clamp to avoid excessively large values
            gap_loss = torch.clamp(gap_loss, max=0.1)  # at most 10% of sequence length
            overlap_loss = torch.clamp(overlap_loss, max=0.1)

            pair_weights = sorted_scores[:-1] * sorted_scores[1:]
            loss = (pair_weights * (gap_loss + overlap_loss)).sum()
            total_loss += loss
            count += 1

        return total_loss / (count or 1)

    def _compute_soft_classification_loss(self, class_logits, class_labels, existence_probs):
        """
        Compute weighted soft classification loss, using existence_probs as weights.
        """
        B, N, C = class_logits.shape
        device = class_logits.device

        # Flatten
        class_logits_flat = class_logits.view(-1, C)  # (B*N, C)
        class_labels_flat = class_labels.view(-1)  # (B*N,)
        existence_flat = existence_probs.view(-1)  # (B*N,)

        # Find valid labels (-1 means ignore)
        valid_mask = (class_labels_flat != -1)
        if not valid_mask.any():
            return torch.tensor(0.0, device=device)

        valid_logits = class_logits_flat[valid_mask]
        valid_labels = class_labels_flat[valid_mask].long()  # ✅ crucial: convert to long (int64)
        valid_weights = existence_flat[valid_mask]

        # Compute cross entropy loss (per sample)
        per_sample_loss = F.cross_entropy(valid_logits, valid_labels, reduction='none')  # (K,)

        # Weighted average
        weighted_loss = (valid_weights * per_sample_loss).sum()
        total_weight = valid_weights.sum()

        if total_weight > 1e-8:
            loss = weighted_loss / total_weight
        else:
            loss = torch.tensor(0.0, device=device)

        return loss