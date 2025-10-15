# data_utils.py

import torch
from torch.utils.data import Dataset
import re

#Extract numerical id
def extract_numeric_id(id_str):
    match = re.search(r"(\d+)$", id_str)  # Recherche le dernier nombre après un ""
    return int(match.group(1)) if match else None

#Fill function to pad missing data
def pad_missing_data(sensor_tensor, image_tensor, labels_tensor):
    if sensor_tensor.shape[0] > image_tensor.shape[0]:
        missing_count = sensor_tensor.shape[0] - image_tensor.shape[0]
        feature_size = image_tensor.shape[1]
        padding = torch.zeros((missing_count, feature_size), dtype=image_tensor.dtype, device=image_tensor.device)
        image_tensor = torch.cat([image_tensor, padding], dim=0)
    elif image_tensor.shape[0] > sensor_tensor.shape[0]:
        missing_count = image_tensor.shape[0] - sensor_tensor.shape[0]
        feature_size = sensor_tensor.shape[1]
        padding = torch.zeros((missing_count, feature_size), dtype=sensor_tensor.dtype, device=sensor_tensor.device)
        sensor_tensor = torch.cat([sensor_tensor, padding], dim=0)

    if labels_tensor.shape[0] < max(sensor_tensor.shape[0], image_tensor.shape[0]):
        missing_count = max(sensor_tensor.shape[0], image_tensor.shape[0]) - labels_tensor.shape[0]
        label_padding = torch.zeros((missing_count,), dtype=labels_tensor.dtype, device=labels_tensor.device)
        labels_tensor = torch.cat([labels_tensor, label_padding], dim=0)

    return sensor_tensor, image_tensor, labels_tensor

#Data augmentation
class AggressiveAugmentation(Dataset):
    """
    Multiply data by 15
    """
    def __init__(self, sensor_data, image_data, labels, multiplier=15):
        self.sensor = sensor_data
        self.image = image_data
        self.labels = labels
        self.multiplier = multiplier

    def __len__(self):
        return len(self.labels) * self.multiplier

    def __getitem__(self, idx):
        real_idx = idx % len(self.labels)
        s = self.sensor[real_idx].clone()
        i = self.image[real_idx].clone()
        y = self.labels[real_idx]

        #90% probability augmentatin
        if torch.rand(1) < 0.9:
            # Gaussian noise
            s = s + torch.randn_like(s) * 0.15
            i = i + torch.randn_like(i) * 0.15

            #Dropout
            mask_s = torch.rand_like(s) > 0.3
            mask_i = torch.rand_like(i) > 0.3
            s = s * mask_s
            i = i * mask_i

            #Random scalling
            s = s * (0.7 + 0.6 * torch.rand(1))
            i = i * (0.7 + 0.6 * torch.rand(1))

        return s, i, y
