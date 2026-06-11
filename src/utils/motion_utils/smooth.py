import torch

import numpy as np



def moving_average_2d(data, window_size):
    """
    Compute the moving average of a 2D array along the frame dimension.

    Parameters:
    - data: A 2D numpy array or torch tensor of shape (num_frames, num_features).
    - window_size: An integer specifying the number of frames to include in the moving average window.

    Returns:
    - A 2D numpy array or torch tensor containing the moving average values with shape (num_frames - window_size + 1, num_features).
    """
    if isinstance(data, np.ndarray):
        num_frames, num_features = data.shape
        smoothed_data = np.zeros((num_frames - window_size + 1, num_features))
        
        for i in range(num_frames - window_size + 1):
            window = data[i:i + window_size, :]
            smoothed_data[i, :] = np.mean(window, axis=0)
        
        return smoothed_data
    
    elif isinstance(data, torch.Tensor):
        num_frames, num_features = data.shape
        smoothed_data = torch.zeros((num_frames - window_size + 1, num_features))
        
        for i in range(num_frames - window_size + 1):
            window = data[i:i + window_size, :]
            smoothed_data[i, :] = torch.mean(window, dim=0)
        
        return smoothed_data
    
    else:
        raise TypeError("Input data should be either a numpy array or a torch tensor.")