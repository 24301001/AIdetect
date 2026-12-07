import paddle
from .enhancement_data import ManifestDataset


class PaddleManifestDataset(ManifestDataset, paddle.io.Dataset):
    """Paddle Dataset interface with audit-friendly pure-Python implementation."""
    pass

