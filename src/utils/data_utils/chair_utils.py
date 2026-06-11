import joblib
import json
import numpy as np


def load_data(filepath):
    ext = filepath.split('.')[-1].lower()
    data = None
    if ext == 'pkl':
        with open(filepath, 'rb') as f:
            data = joblib.load(f)
    elif ext == 'json':
        with open(filepath, 'r') as f:
            data = json.load(f)
    elif ext == 'npy':
        try:
            data = np.load(filepath, allow_pickle=True).item()
        except:
            data = np.load(filepath, allow_pickle=True)

    return data
