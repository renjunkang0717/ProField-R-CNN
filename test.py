# Using Faster R-CNN for multi-modal protocol field segmentation
from xml.sax.handler import all_features

from numba.np.new_arraymath import np_select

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
from sklearn.metrics import f1_score, precision_score, recall_score

test = 1
num_classes = 8

def intervals_to_mask(intervals, length):
    """
    Convert a list of intervals to a binary mask.

    Args:
        intervals: np.array of shape (N, 2), each row [start, end)
        length: int, total sequence length (e.g., total number of characters)

    Returns:
        mask: np.array of shape (length,), dtype=bool or int
    """
    mask = np.zeros(length, dtype=int)
    for start, end in intervals:
        # Note: end is exclusive? Here it is treated as [start, end) (common in Python slicing)
        # If your data uses closed interval [start, end], please use end+1
        mask[start:end] = 1
    return mask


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
    def __init__(self, sizes=(0, 1, 2, 4, 6, 8)):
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


def greedy_select_contiguous_covering(anchors, probs, data_len):
    """
    Use greedy algorithm to select a contiguous sequence of anchors covering from 0 to data_len

    Args:
        anchors: List[List[float or int]], shape like [[s1, e1], [s2, e2], ...]
        probs:   List[float], probability of each anchor
        data_len: int, total length, requiring coverage of [0, data_len]

    Returns:
        selected_anchors: List[List[float]], selected anchors (in order)
        selected_indices: List[int], original indices
        total_log_prob: float, total log probability (for evaluation)
    """
    if len(anchors) == 0:
        return [], [], float('-inf')

    # Pack anchors and probs, sort by start
    candidates = [(anchors[i][0], anchors[i][1], probs[i], i)
                  for i in range(len(anchors))]
    candidates.sort()  # sort by start

    selected_anchors = []
    selected_indices = []
    total_log_prob = 0.0
    current_pos = 0  # current position to start from

    while current_pos <= data_len:
        # Find all anchors that can be connected: start == current_pos
        available = [(start, end, prob, idx)
                     for start, end, prob, idx in candidates
                     if start == current_pos and end > start]  # exclude degenerate intervals

        if not available:
            break  # no available anchor, path interrupted

        # Greedy: choose the one with highest probability
        best_anchor = max(available, key=lambda x: x[2])  # max by prob
        _, end, prob, idx = best_anchor

        # Add to result
        selected_anchors.append([current_pos, end])
        selected_indices.append(idx)
        total_log_prob += np.log(prob + 1e-8)

        # Update current position
        current_pos = end

    return selected_anchors, selected_indices, total_log_prob


def get_most_common_per_column(two_d_list):
    """
    For a 2D list, find the most frequent label per column.

    Args:
    two_d_list (list of list): 2D list containing labels

    Returns:
    list: List of most common labels for each column
    """
    # Ensure input is not empty
    if not two_d_list or not two_d_list[0]:
        return []

    # Get number of columns
    num_columns = len(two_d_list[0])

    # Initialize result list
    result = []

    # Iterate over each column
    for col_idx in range(num_columns):
        # Extract all labels of the current column
        column_labels = [row[col_idx] for row in two_d_list]

        # Use Counter to count occurrences of each label
        counter = Counter(column_labels)

        # Get the most common label
        most_common = counter.most_common(1)[0][0]

        # Add to result list
        result.append(most_common)

    return result


def intervals_to_full_labels(intervals, labels, total_length=None, default_label=0):
    """
    Convert intervals and corresponding labels into a full-length label sequence.
    Automatically ignore intervals with label == -1 (considered invalid or background).

    Args:
        intervals: array-like, shape (N, 2), each row [start, end)
        labels: array-like, shape (N,), category label for each interval
        total_length: int, total length of output sequence. If None, use max end from intervals
        default_label: int, default label for positions not covered by any valid interval

    Returns:
        full_labels: np.ndarray, shape (total_length,)
    """
    intervals = np.array(intervals)
    labels = np.array(labels)

    # If input is empty
    if len(intervals) == 0:
        length = total_length if total_length is not None else 0
        return np.full(length, default_label, dtype=labels.dtype if labels.size > 0 else int)

    # Determine output length
    if total_length is None:
        total_length = int(intervals[:, 1].max())

    # Initialize output array
    full_labels = np.full(total_length, default_label, dtype=labels.dtype if labels.size > 0 else int)

    # Process only intervals with label != -1
    for (start, end), label in zip(intervals, labels):
        if label == -1:
            continue  # skip invalid label
        start, end = int(start), int(end)
        if start < total_length:  # avoid out of bounds
            full_labels[start:min(end, total_length)] = label

    return full_labels

def expand_labels_by_anchors(anchors, labels):
    """
    For each anchor, replicate its label (end - start) times to generate a full label sequence

    Args:
        anchors: List[List[int]], shape like [[start, end], ...]
        labels:  List, label for each anchor (can be str, int, etc.)

    Returns:
        full_labels: List, expanded full label sequence
    """
    full_labels = []
    for (start, end), label in zip(anchors, labels):
        if end > start:
            full_labels.extend([label] * (end - start))
    return full_labels

def align_length(arr, target_length, pad_value=0):
    """
    Adjust arr to target length:
    - If too long → truncate
    - If too short → pad with pad_value at the end
    """
    if len(arr) > target_length:
        return arr[:target_length]          # truncate
    elif len(arr) < target_length:
        padding = np.full(target_length - len(arr), pad_value, dtype=arr.dtype)
        return np.concatenate([arr, padding])  # pad
    else:
        return arr.copy()

if __name__ == "__main__":
    csv_paths = [r"D:\pythonProject\Field Boundary Identification dabao\data\arp.csv",]

    max_len = 64
    num_epochs = 10
    batch_size = 256
    can_boxes_threshold = 0.9
    box_num = 32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Generate candidate anchor boxes
    can_boxes_generator = OneDimensionalcan_boxes_generatorGenerator(sizes=(1, 2, 4, 6, 8))
    can_boxes_list = can_boxes_generator.generate_can_boxes(max_len)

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
        data, true_can_boxes_class_labels, boxes, box_labels, mask, data_len = data_processing.read_csv(path, max_len,  can_boxes_list)

        # Extract features (e.g., via calculate_features function)
        data, features = calculate_features(data, data_len)
        all_data.append(data)
        all_features.append(features)
        all_can_boxes_class_labels.append(true_can_boxes_class_labels)
        all_boxes.append(boxes)
        all_boxes_labels.append(box_labels)
        all_mask.append(mask)
        all_data_len.append(data_len)

    # Concatenate data from all files
    beforenormalize_combined_data = torch.from_numpy(np.concatenate(all_data, axis=0)).float()
    beforenormalize_combined_features = torch.from_numpy(np.concatenate(all_features, axis=0)).float()
    combined_can_boxes_class_labels = torch.tensor(np.concatenate(all_can_boxes_class_labels, axis=0))
    combined_true_boxes = torch.tensor(np.concatenate(all_boxes, axis=0))
    combined_can_boxes_labels = torch.tensor(np.concatenate(all_boxes_labels, axis=0))
    combined_mask = torch.tensor(np.concatenate(all_mask, axis=0)).float()
    combined_all_data_len = torch.tensor(np.concatenate(all_data_len, axis=0))

    # Compute mean and std per channel: along data dimension (dim=1)
    mean = beforenormalize_combined_data.mean(dim=1, keepdim=True)  # [batch_size, channels, 1]
    std = beforenormalize_combined_data.std(dim=1, keepdim=True) + 1e-8  # add small epsilon to avoid division by zero
    normalize_combined_data = (beforenormalize_combined_data - mean) / std

    # Compute mean and std per channel: along data dimension (dim=2)
    mean = beforenormalize_combined_features.mean(dim=2, keepdim=True)  # [batch_size, channels, 1]
    std = beforenormalize_combined_features.std(dim=2, keepdim=True) + 1e-8  # add small epsilon to avoid division by zero
    normalize_combined_features = (beforenormalize_combined_features - mean) / std

    # Compute total number of samples
    num_samples_total = normalize_combined_data.shape[0]

    # Set payload part boxes to -1, -1
    max_vals_np = np.concatenate(all_data_len)
    can_boxes_tensor = torch.tensor(can_boxes_list).expand(num_samples_total, torch.tensor(can_boxes_list).shape[0],
                                                      torch.tensor(can_boxes_list).shape[1])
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
    test_loader = DataLoader(dataset=dataset, batch_size=64, shuffle=True)

    # Initialize model and load trained parameters
    model = Fast_RCNN_1d.FasterRCNNWith1D(num_classes=8)
    model.load_state_dict(torch.load('3layer_16channel_roi16_epoch_2.pth'))

    # Deploy on GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()  # set to evaluation mode

    list_pred_labels = []
    list_pred_boxes_probs = []

    for batch_idx, batch in enumerate(test_loader):
        input_data = batch['input_data']
        can_boxes_class_labels = batch['can_boxes_class_labels']
        true_boxes = batch['true_boxes']
        can_boxes_labels = batch['can_boxes_labels']
        can_boxes = batch['can_boxes']
        mask = batch['mask']
        data_len = batch['data_len']
        features = batch['features']

        outputs = model(input_data, targets={
            'can_boxes_class_labels': can_boxes_class_labels,
            'true_boxes': true_boxes,
            'can_boxes_labels': can_boxes_labels,
            'can_boxes': can_boxes,
            'mask': mask,
            'data_len': data_len,
            'features': features
        })

        # Collect outputs
        list_pred_labels.append(outputs['predicted_labels'].tolist())
        list_pred_boxes_probs.append(outputs['existence_probs'].tolist())  # assume each shape is [N_i, 4]

    pred_labels = [item for sublist in list_pred_labels for item in sublist]
    pred_boxes_probs = [item for sublist in list_pred_boxes_probs for item in sublist]

    # Compute column means
    col_means = [sum(col) / len(col) for col in zip(*pred_boxes_probs)]

    # Call function
    selected_anchors, selected_indices, _ = greedy_select_contiguous_covering(can_boxes_list, col_means, data_len[0])

    # Get most common label per column
    common_labels = get_most_common_per_column(pred_labels)

    # Extract corresponding elements
    selected_labels = [common_labels[i] for i in selected_indices]

    long_labels = expand_labels_by_anchors(selected_anchors, selected_labels)

    mask = ~np.all(boxes[0] == -1, axis=1)
    true_intervals = boxes[0][mask]
    pred_intervals = np.array(selected_anchors)

    true_point = true_intervals[:, 0]
    pred_point = pred_intervals[:, 0]

    coverage = np.mean(np.isin(pred_point, true_point))

    pred_full_labels = intervals_to_full_labels(np.array(selected_anchors), np.array(selected_labels))

    np_can_boxes = np.array(can_boxes_list)
    np_true_can_boxes_class_labels = np.array(true_can_boxes_class_labels[0])

    true_full_labels = intervals_to_full_labels(np_can_boxes, np_true_can_boxes_class_labels)

    true_full_labels = align_length(true_full_labels, len(pred_full_labels), pad_value=-1)

    f1 = f1_score(true_full_labels, pred_full_labels, average='weighted')

    print("Field segmentation accuracy:", coverage)
    print("Semantic recognition F1:", f1)