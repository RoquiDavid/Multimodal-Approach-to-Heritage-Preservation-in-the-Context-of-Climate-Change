# config.py

import torch
import random
import numpy as np

#Configuration
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [42, 7, 21, 22, 23, 24, 25, 26, 27, 28]

#Hyper parameters
COMMON_CONFIG = {
    'latent_dim': 32,      # Reduce because small dataset
    'num_latents': 4,      # Reduce because small dataset
    'hidden_dim': 64,
    'dropout': 0.4,        # Prevent overfitting
    'num_heads': 2,
    'num_layers': 1,
}
