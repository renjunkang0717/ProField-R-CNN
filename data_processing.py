# Used to read file and process it into numpy array
import pandas as pd
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def expand_labels(boxes, labels):
    results = []

    for i in range(len(labels)):
        label_seq = []
        tokens = labels[i].split()

        for j, (start, end) in enumerate(boxes[i]):
            # Fill positions from start to end-1 with label[j]
            label_seq.extend([tokens[j]] * (end - start))

        results.append(label_seq)

    return results, np.array(tokens)

def convert_and_pad(nested_list, max_len):
    result = []
    for sublist in nested_list:
        # Convert each element to integer
        int_sublist = [int(x) for x in sublist]
        # Pad with zeros to max_len length
        padded_sublist = int_sublist + [0] * (max_len - len(int_sublist))
        result.append(padded_sublist)
    return result

def pad_boxes(boxes_list, m, fill_value=(-1, -1)):
    padded_boxes = []
    for boxes in boxes_list:
        n = boxes.shape[0]
        if n >= m:
            padded_boxes.append(boxes[:m])  # Truncate
        else:
            pad_len = m - n
            pad_array = np.array([fill_value] * pad_len)
            padded = np.vstack([boxes, pad_array])  # Pad with (-1, -1)
            padded_boxes.append(padded)
    return padded_boxes

def compute_labels_batch(can_boxes, boxes_batch, threshold):
    """
    can_boxes: (M, 2) represents M can_boxes, each [start, end]
    boxes_batch: (B, N, 2) represents B samples, each with N boxes
    threshold: float, IOU threshold
    Returns: (B, M) label array
    """
    B, N, _ = boxes_batch.shape
    M = len(can_boxes)
    labels_batch = []

    for b in range(B):
        labels = [0] * M  # Default to 0
        boxes = boxes_batch[b]  # Current sample's boxes, shape: (N, 2)

        for i, (s1, e1) in enumerate(can_boxes):
            len_can_boxes = e1 - s1 + 1

            for j, (s2, e2) in enumerate(boxes):
                len_box = e2 - s2 + 1
                start = max(s1, s2)
                end = min(e1, e2)

                if start > end:
                    continue  # No intersection

                intersection = end - start + 1
                longer_len = max(len_can_boxes, len_box)

                if intersection / longer_len >= threshold:
                    labels[i] = 1
                    break  # Exit once a satisfying box is found

        labels_batch.append(labels)

    return labels_batch

def read_csv(path, max_len, can_boxes):
    # Read CSV file
    max_num_boxes = 32

    df = pd.read_csv(path)
    filed_labels = df['Field labels'].values
    boundary = df['Boundary'].values
    data = df.iloc[:, 3:3+max_len].values

    # Process each string
    boxes = []
    for s in boundary:
        # Convert string to integer array
        arr = np.array(list(map(int, s.split())))
        # Create sliding window (pairs of adjacent elements)
        pairs = sliding_window_view(arr, window_shape=2)
        boxes.append(pairs)

    # Pad to fixed length to enable tensor conversion
    padded_boxes = pad_boxes(boxes, max_num_boxes)

    # Compute can_boxes labels
    can_boxes_labels = compute_labels_batch(can_boxes, np.array(boxes), threshold=1)

    labels, boxes_labels = expand_labels(np.array(boxes), filed_labels)
    # Call function

    arr = np.array(can_boxes_labels[0])
    # Create result array: first convert all 0 to -1
    can_boxes_class_labels = np.where(arr == 0, -1, arr)  # Convert 0 to -1, keep 1 as 1
    # Get indices of all ones
    ones_indices = np.where(can_boxes_class_labels == 1)[0]
    # Replace these positions with corresponding labels
    can_boxes_class_labels[ones_indices] = boxes_labels

    padding_labels = convert_and_pad(labels, max_len)

    # Use list comprehension to get length of each sublist
    lengths = [len(sublist) - 1 for sublist in labels]

    # --- Processing ---
    num_rows = data.shape[0]  # Number of rows

    # 1. Create a zero array of shape (num_rows, max_len)
    result = np.zeros((num_rows, max_len), dtype=data.dtype)  # Keep original data type

    # 2. Iterate over each row, copy first lengths[i] elements from original array to result array
    for i, length in enumerate(lengths):
        # Note: if length > number of columns in original array, array_2d[i, :length] will be automatically truncated
        result[i, :length] = data[i, :length]

    # Step 2: Generate mask matrix
    mask = []
    for row in labels:
        row_mask = [float(1)] * len(row) + [float(0)] * (max_len - len(row))
        mask.append(row_mask)

    can_boxes_class_labels_expanded = np.tile(can_boxes_class_labels, (result.shape[0], 1))

    return result, np.array(can_boxes_class_labels_expanded), np.array(padded_boxes), np.array(can_boxes_labels), np.array(mask), np.array(lengths)