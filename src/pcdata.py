import pickle
import numpy as np

import pc2vox
import sampling

from pathlib import Path
from torch.utils.data import Dataset


def read_blk_sparse(filename):
    """Loads a Pickle (.pkl) file containing a PC block as a list of coordinates."""

    with open(filename, 'rb') as f:
        pts = pickle.load(f)

    coords = pts.astype(np.int32)
    feats = np.ones((coords.shape[0], 1), dtype=np.float32)

    return {"blk_in": (coords, feats), "filename": filename}


def read_blk_sparse_sr(filename, sfactor):
    """Loads a Pickle (.pkl) file containing a PC block as a list of coordinates."""

    with open(filename, 'rb') as f:
        pts = pickle.load(f)

    coords_hr = pts.astype(np.int32)
    feats_hr = np.ones((coords_hr.shape[0], 1), dtype=np.float32)

    # Down and Up-sample coordinates
    pts_lr, _ = sampling.pc_downsampling(pts, sfactor)
    pts_lr = sampling.pc_upsampling(pts_lr, sfactor)

    coords_lr = pts_lr.astype(np.int32)
    feats_lr = np.ones((coords_lr.shape[0], 1), dtype=np.float32)

    return {"blk_in": (coords_lr, feats_lr), "blk_out": (coords_hr, feats_hr)}


class PCdataFolder(Dataset):
    """Load a Point Cloud folder database. Training and testing image samples
    are respectively stored in separate directories.
    """

    def __init__(self, root, super_res=False, sfactor=2):
        splitdir = Path(root)

        if not splitdir.is_dir():
            raise RuntimeError(f'Invalid directory "{root}"')

        self.samples = [f for f in splitdir.iterdir() if f.is_file()]

        self.super_res = super_res
        self.sf = sfactor

    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            .
        """
        if self.super_res:
            blk = read_blk_sparse_sr(self.samples[index], self.sf)
        else:
            blk = read_blk_sparse(self.samples[index])

        return blk

    def __len__(self):
        return len(self.samples)
