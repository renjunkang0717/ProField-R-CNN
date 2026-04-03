# Using Faster R-CNN for multi-modal protocol field segmentation
from xml.sax.handler import all_features

import data_processing
import numpy as np
from collections import defaultdict
from collections import Counter
from sklearn.metrics import mutual_info_score
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import os
import Fast_RCNN_1d


def calculate_column_entropy(data):
    """
    Calculate the entropy of each column in a 2D array.
    Args:
        data: 2D array or list, shape (n_samples, n_features)
    Returns:
        entropies: 1D list containing entropy values for each column
    """
    data = np.array(data)
    n_samples, n_features = data.shape
    entropies = []

    for col in range(n_features):
        column_data = data[:, col]
        value_counts = Counter(column_data)
        probabilities = np.array(list(value_counts.values())) / n_samples
        entropy = -np.sum(probabilities * np.log2(probabilities + 1e-12))  # prevent log(0)
        entropies.append(entropy)
    return np.array(entropies)


def detect_high_freq_2grams(data, threshold_precent):
    """
    Detect whether adjacent columns form a high-frequency 2-gram, and return a marker matrix

    Args:
        data (np.ndarray): 2D array, shape (n_samples, n_features)
        threshold (int): High frequency threshold, 2-gram is considered high-frequency if its count > threshold

    Returns:
        result (np.ndarray): Boolean 2D array with the same shape as data,
                             result[i, j] indicates whether data[i,j] and data[i,j+1] form a high-frequency 2-gram
    """
    if data.ndim != 2:
        raise ValueError("Input must be a 2D array")

    n_samples, n_features = data.shape
    result = np.zeros_like(data, dtype=np.int8)

    for j in range(n_features - 2):

        counter = defaultdict(int)
        for i in range(n_samples - 1):
            pair = (data[i , j], data[i, j + 1])
            counter[pair] += 1

        for i in range(n_samples):
            pair = (data[i , j], data[i, j + 1])
            if counter[pair] > threshold_precent * n_samples:
                result[i, j] = 1
            else:
                result[i, j] = -1
    return result


def compute_adjacent_mutual_info(data):
    """
    Compute mutual information between adjacent columns

    Args:
        data: 2D NumPy array, shape (n_samples, n_features)

    Returns:
        mi_values: 1D array of length n_features - 1,
                   each element is the mutual information between column i and column i+1
    """
    len = data.shape[0]
    n_features = data.shape[1]
    mi_values = []

    for i in range(n_features - 1):
        col1 = data[:, i]
        col2 = data[:, i + 1]
        mi = mutual_info_score(col1, col2)
        mi_values.append(mi)
    mi_values.append(0)
    np_mi_values = np.array(mi_values)
    result = np.tile(np_mi_values, (len, 1))
    return result

def calculate_features(data, data_len):
    # Calculate entropy as feature
    entropies = calculate_column_entropy(data)
    feature_entropies = np.tile(entropies, (data.shape[0], 1))  # shape: (5, 3)

    # Use whether the element forms a high-frequency 2-gram with the next element as feature
    feature_ngram_next = detect_high_freq_2grams(data, threshold_precent = 0.2)

    # Use mutual information as feature
    feature_info_score = compute_adjacent_mutual_info(data)

    # Stack arrays along a new axis (axis=1)
    combined_features = np.stack((data, feature_entropies, feature_ngram_next, feature_info_score), axis=1)

    # Create time step index matrix: shape (data_len,)
    time_steps = np.arange(data.shape[1])

    # Use broadcasting: (batch_size, 1) vs (data_len,) -> (batch_size, data_len)
    # Generate a boolean mask: for each batch i, positions where time_steps >= lengths[i] are True
    mask = time_steps >= data_len[:, None]  # shape: (batch_size, data_len)

    # Expand mask to channel dimension: (batch_size, 1, data_len)
    mask = mask[:, None, :]  # now shape is (batch_size, 1, data_len)
    mask_reshaped = mask.squeeze(1)

    # Apply mask, set positions beyond length to 0
    data[mask_reshaped] = 0
    feature_entropies[mask_reshaped] = 0
    feature_ngram_next[mask_reshaped] = 0
    feature_info_score[mask_reshaped] = 0

    features = np.stack([feature_entropies, feature_ngram_next, feature_info_score], axis = 1)

    return  data, features

def compute_labels(can_boxes, boxes, threshold):
    labels = [-1] * len(can_boxes)  # default to -1

    for i, (s1, e1) in enumerate(can_boxes):
        len_can_boxes = e1 - s1 + 1

        for j, (s2, e2) in enumerate(boxes):
            len_box = e2 - s2 + 1
            start = max(s1, s2)
            end = min(e1, e2)

            if start > end:
                continue  # no intersection

            intersection = end - start + 1
            longer_len = max(len_can_boxes, len_box)

            if intersection / longer_len > threshold:
                labels[i] = 1
                break  # exit once a satisfying box is found

    return labels


def mask_invalid_boxes(boxes_tensor, max_vals_np):
    """
    Set intervals in boxes_tensor that exceed the corresponding max_vals to [-1, -1]

    Args:
        boxes_tensor: torch.Tensor, shape (a, b, 2), representing [start, end]
        max_vals_np: np.ndarray, shape (a,), maximum allowed position for each sample

    Returns:
        torch.Tensor: Modified boxes, out-of-bounds intervals become [-1, -1]
    """
    a, b, _ = boxes_tensor.shape
    device = boxes_tensor.device

    # Convert to tensor and expand
    max_vals = torch.tensor(max_vals_np, dtype=torch.float32, device=device).view(a, 1, 1)

    # Check for out-of-bounds
    exceeds = boxes_tensor > max_vals  # broadcast comparison
    invalid = exceeds.any(dim=-1, keepdim=True)  # (a, b, 1)

    # Construct fill value
    fill_val = torch.tensor([-1, -1], dtype=boxes_tensor.dtype, device=device)
    fill_tensor = fill_val.view(1, 1, 2).expand_as(boxes_tensor)

    # Replace
    result = torch.where(invalid.expand_as(boxes_tensor), fill_tensor, boxes_tensor)
    return result

# Generate 1D anchor boxes
class OneDimensionalcan_boxes_generatorGenerator:
    def __init__(self, sizes=(0, 1, 2, 4, 8)):
        """
        Initialize 1D anchor box generator.

        Args:
            sizes (tuple): Size of each anchor box (length extended from current point).
        """
        self.sizes = sizes

    def generate_can_boxes(self, length):
        """
        Generate anchor boxes based on the length of the input signal.

        Args:
            length (int): Length of the input signal.

        Returns:
            can_boxes (list of list): List of anchor boxes, each represented as [start, end].
        """
        can_boxes = []
        for i in range(length):
            for size in self.sizes:
                if i + size <= length:
                    can_boxes.append([i, i + size])
                else:
                    # Skip if out of range
                    continue
        return can_boxes


class CustomDataset(Dataset):
    def __init__(self, data_dict):
        """
        Receives a dictionary containing all data, each key corresponds to a tensor.

        Args:
            data_dict (dict): Dictionary containing the following keys:
                - 'input_data': [num_samples, channels, max_len]
                - 'labels': [num_samples, num_boxes]
                - 'true_boxes': [num_samples, num_boxes, 2]
                - 'boxes_labels': [num_samples, num_can_boxes]
                - 'can_boxes': [num_samples, num_can_boxes, 2]
        """
        self.data = data_dict
        self.num_samples = data_dict['input_data'].shape[0]


    def __len__(self):
        return self.num_samples


    def __getitem__(self, idx):
        return {
            'input_data': self.data['input_data'][idx],
            'can_boxes_class_labels': self.data['can_boxes_class_labels'][idx],
            'true_boxes': self.data['true_boxes'][idx],
            'can_boxes_labels': self.data['can_boxes_labels'][idx],
            'can_boxes': self.data['can_boxes'][idx],
            'mask': self.data['mask'][idx],
            'data_len': self.data['data_len'][idx],
            'features': self.data['features'][idx]
        }


def rank_encode_and_normalize(data):
    """
    Perform rank encoding on each column of a 2D NumPy array and normalize to [0, 1].

    Args:
        data: np.ndarray, shape (N, L), N samples, L fields

    Returns:
        encoded: np.ndarray, shape (N, L), dtype=float32, values in [0, 1]
    """
    N, L = data.shape
    encoded = np.zeros((N, L), dtype=np.float32)

    for col in range(L):
        col_data = data[:, col]
        # Get unique values and sort
        unique_vals = np.unique(col_data)
        num_unique = len(unique_vals)

        # Build value-to-rank mapping (0-based)
        rank_map = {val: idx for idx, val in enumerate(unique_vals)}

        # Map to ranks
        ranked = np.array([rank_map[val] for val in col_data], dtype=np.float32)

        # Normalize to [0, 1]
        if num_unique > 1:
            normalized = ranked / (num_unique - 1)
        else:
            normalized = ranked * 0.0  # all values same, output 0

        encoded[:, col] = normalized

    return encoded

if __name__ == "__main__":

    # Parameter settings
    csv_paths = [
        r"D:\pythonProject\Field Boundary Identification dabao\data\arp.csv",
        r"D:\pythonProject\Field Boundary Identification dabao\data\dnp3.csv",
        r"D:\pythonProject\Field Boundary Identification dabao\data\ip.csv",
        r"D:\pythonProject\Field Boundary Identification dabao\data\modbus_3000.csv",
        r"D:\pythonProject\Field Boundary Identification dabao\data\nbns_3000.csv",
        r"D:\pythonProject\Field Boundary Identification dabao\data\ntp.csv",
        r"D:\pythonProject\Field Boundary Identification dabao\data\smb_3000.csv",
        r"D:\pythonProject\Field Boundary Identification dabao\data\udp_3000.csv"
    ]

    roi_size = 16

    num_classes = 9
    max_len = 64
    num_epochs = 10
    batch_size = 256
    box_num = 32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Generate candidate anchor boxes
    can_boxes_generator = OneDimensionalcan_boxes_generatorGenerator(sizes=(1, 2, 4, 6, 8))
    can_boxes = can_boxes_generator.generate_can_boxes(max_len)

    all_data = []
    all_can_boxes_class_labels = []
    all_boxes = []
    all_boxes_labels = []
    all_mask = []
    all_data_len = []
    all_features = []

    # Loop to read and process each CSV file
    for path in csv_paths:
        print(f"Processing file: {path}")
        data, can_boxes_class_labels, boxes, box_labels, mask, data_len = data_processing.read_csv(path, max_len, can_boxes)

        # Extract features (e.g., via calculate_features function)
        data, features = calculate_features(data, data_len)

        # Perform rank encoding + normalization
        encoded_data = rank_encode_and_normalize(data)

        all_data.append(encoded_data)
        all_features.append(features)
        all_can_boxes_class_labels.append(can_boxes_class_labels)
        all_boxes.append(boxes)
        all_boxes_labels.append(box_labels)
        all_mask.append(mask)
        all_data_len.append(data_len)

    # Concatenate data from all files
    beforenormalize_combined_data = torch.from_numpy(np.concatenate(all_data, axis=0)).float()
    beforenormalize_combined_features = torch.from_numpy(np.concatenate(all_features, axis=0)).float()
    combined_can_boxes_class_labels = torch.tensor(np.concatenate(all_can_boxes_class_labels, axis=0))
    combined_true_boxes= torch.tensor(np.concatenate(all_boxes, axis=0))
    combined_can_boxes_labels = torch.tensor(np.concatenate(all_boxes_labels, axis=0))
    combined_mask = torch.tensor(np.concatenate(all_mask, axis=0)).float()
    combined_all_data_len = torch.tensor(np.concatenate(all_data_len, axis=0))


    # Compute mean and std per channel: along data dimension (dim=1)
    mean = beforenormalize_combined_data.mean(dim=1, keepdim=True)  # [batch_size, channels, 1]
    std = beforenormalize_combined_data.std(dim=1, keepdim=True) + 1e-8  # [batch_size, channels, 1], add small epsilon to avoid division by zero
    normalize_combined_data = (beforenormalize_combined_data - mean) / std

    # Compute mean and std per channel: along data dimension (dim=2)
    mean = beforenormalize_combined_features.mean(dim=2, keepdim=True)  # [batch_size, channels, 1]
    std = beforenormalize_combined_features.std(dim=2, keepdim=True) + 1e-8  # [batch_size, channels, 1], add small epsilon to avoid division by zero
    normalize_combined_features = (beforenormalize_combined_features - mean) / std

    # Compute total number of samples
    num_samples_total = normalize_combined_data.shape[0]

    # Set payload part boxes to -1, -1
    max_vals_np = np.concatenate(all_data_len)
    can_boxes_tensor = torch.tensor(can_boxes).expand(num_samples_total, torch.tensor(can_boxes).shape[0], torch.tensor(can_boxes).shape[1])
    can_boxes_tensor = mask_invalid_boxes(can_boxes_tensor, max_vals_np)

    # Build targets dictionary
    targets = {
        'input_data': normalize_combined_data.to(device),
        'can_boxes_class_labels': combined_can_boxes_class_labels.to(device),
        'true_boxes': combined_true_boxes.to(device),
        'can_boxes_labels': combined_can_boxes_labels.to(device),
        'can_boxes': can_boxes_tensor.to(device),
        'mask': combined_mask.to(device),
        'data_len': combined_all_data_len.to(device),
        'features': normalize_combined_features.to(device)
    }

    # Create dataset and dataloader
    dataset = CustomDataset(targets)
    train_loader = DataLoader(dataset=dataset, batch_size=256, shuffle=True)

    # Instantiate model
    model = Fast_RCNN_1d.FasterRCNNWith1D()  # Assuming 9 classes (including background)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Set optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Start training
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for batch_idx, batch in enumerate(train_loader):
            input_data = batch['input_data']
            can_boxes_class_labels = batch['can_boxes_class_labels']
            true_boxes = batch['true_boxes']
            can_boxes_labels = batch['can_boxes_labels']
            can_boxes = batch['can_boxes']
            mask = batch['mask']
            data_len = batch['data_len']
            features = batch['features']

            optimizer.zero_grad()

            outputs = model(input_data, targets={
                'can_boxes_class_labels': can_boxes_class_labels,
                'true_boxes': true_boxes,
                'can_boxes_labels': can_boxes_labels,
                'can_boxes': can_boxes,
                'mask': mask,
                'data_len':data_len,
                'features': features
            })


            existence_loss = outputs['existence_loss']
            classification_loss = outputs['classification_loss']
            continuous_loss = outputs['continuous_loss']
            total_loss = outputs['total_loss']

            total_loss.backward()
            optimizer.step()

            # Output loss info per batch
            print(f"[Epoch {epoch + 1}, Batch {batch_idx + 1}] Existence loss: {existence_loss.item():.4f} Continuous loss: {continuous_loss.item():.4f} Classification loss: {classification_loss.item():.4f}")
            # If needed to accumulate loss for other purposes (e.g., computing average loss later), keep it
            running_loss += total_loss.item()

        # Save model
        torch.save(model.state_dict(), f'3layer_16channel_roi16_epoch_{epoch+1}.pth')

    print('Finished Training')