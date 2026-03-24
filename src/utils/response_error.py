import os
import pandas as pd
from src.exceptions.not_found_error import NotFoundError

def load_dataset(path):
    if not os.path.exists(path):
        raise NotFoundError("[Error] File path tidak ditemukan")

    data = pd.read_csv(path)

    if data.empty:
        raise ValueError("[Error] Data file kosong")

    return data