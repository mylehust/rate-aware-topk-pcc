import torchac
import numpy as np
import torch

class ResidualCoder():

    def __init__(self) -> None:
        pass

    def _get_cdf(self, x_hat_f: torch.Tensor):
        zeros = torch.zeros_like(x_hat_f)
        ones = torch.ones_like(x_hat_f)
        cdf = torch.concat((zeros, 1-x_hat_f, ones), axis=-1)

        return cdf

    def compress(self, mask: torch.Tensor, x_hat_f: torch.Tensor):
        """ Compresses losslessly occupancy values from mask using the values from 
        x_hat_f as the probability of voxel value being equal to 1.
        """

        cdf = self._get_cdf(x_hat_f).cpu()        
        mask = mask.to(torch.int16).cpu()
        bitstream = torchac.encode_float_cdf(cdf, mask, check_input_bounds=True)

        return bitstream
    
    def decompress(self, bitstream: bytes, x_hat_f: np.ndarray):
        """ Decompresses losslessly occupancy values coded in bitstream using the values from 
        x_hat_f as the probability of voxel value being equal to 1.
        """

        cdf = self._get_cdf(x_hat_f).cpu()
        mask = torchac.decode_float_cdf(cdf, bitstream)
        
        return mask

