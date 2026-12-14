import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

import MinkowskiEngine as ME

import sparse_utils
from utils import update_registered_buffers
from residual_coder import ResidualCoder
from integerization.conv_quant_layers import SparseConv3di, SparseConvTranspose3di
from entropy_coding.entropy_models import EntropyBottleneck, GaussianConditional


class IR_Block(nn.Module):

    def __init__(self, num_filters):
        super().__init__()

        self.conv_a1 = ME.MinkowskiConvolution(
            in_channels=num_filters,
            out_channels=num_filters//4,
            kernel_size=5,
            stride=1,
            bias=True,
            dimension=3)

        self.conv_b1 = ME.MinkowskiConvolution(
            in_channels=num_filters,
            out_channels=num_filters//4,
            kernel_size=3,
            stride=1,
            bias=True,
            dimension=3)
        self.conv_b2 = ME.MinkowskiConvolution(
            in_channels=num_filters//4,
            out_channels=num_filters//4,
            kernel_size=3,
            stride=1,
            bias=True,
            dimension=3)

        self.conv_c1 = ME.MinkowskiConvolution(
            in_channels=num_filters,
            out_channels=num_filters//4,
            kernel_size=1,
            stride=1,
            bias=True,
            dimension=3)
        self.conv_c2 = ME.MinkowskiConvolution(
            in_channels=num_filters//4,
            out_channels=num_filters//4,
            kernel_size=3,
            stride=1,
            bias=True,
            dimension=3)
        self.conv_c3 = ME.MinkowskiConvolution(
            in_channels=num_filters//4,
            out_channels=num_filters//4,
            kernel_size=1,
            stride=1,
            bias=True,
            dimension=3)

        self.conv_d1 = ME.MinkowskiConvolution(
            in_channels=num_filters,
            out_channels=num_filters//4,
            kernel_size=1,
            stride=1,
            bias=True,
            dimension=3)
        self.conv_d2 = ME.MinkowskiConvolution(
            in_channels=num_filters//4,
            out_channels=num_filters//4,
            kernel_size=(3,1,1),
            stride=1,
            bias=True,
            dimension=3)
        self.conv_d3 = ME.MinkowskiConvolution(
            in_channels=num_filters//4,
            out_channels=num_filters//4,
            kernel_size=(1,3,1),
            stride=1,
            bias=True,
            dimension=3)
        self.conv_d4 = ME.MinkowskiConvolution(
            in_channels=num_filters//4,
            out_channels=num_filters//4,
            kernel_size=(1,1,3),
            stride=1,
            bias=True,
            dimension=3)
        
        self.relu = ME.MinkowskiReLU(inplace=True)


    def forward(self, indata):

        branch1 = self.relu(self.conv_a1(indata))

        branch2 = self.relu(self.conv_b1(indata))
        branch2 = self.relu(self.conv_b2(branch2))

        branch3 = self.relu(self.conv_c1(indata))
        branch3 = self.relu(self.conv_c2(branch3))
        branch3 = self.relu(self.conv_c3(branch3))

        branch4 = self.relu(self.conv_d1(indata))
        branch4 = self.relu(self.conv_d2(branch4))
        branch4 = self.relu(self.conv_d3(branch4))
        branch4 = self.relu(self.conv_d4(branch4))

        branches = (branch1, branch2, branch3, branch4)

        out = indata + ME.cat(branches)
        
        return out


class AnalysisTransform(nn.Module):
    """The analysis transform."""

    def __init__(self, num_filters, inout_channels, latent_channels):
        super().__init__()

        self.conv0 = ME.MinkowskiConvolution(
            in_channels=inout_channels,
            out_channels=num_filters,
            kernel_size=3,
            stride=2,
            bias=True,
            dimension=3)

        self.res0 = IR_Block(num_filters)

        self.conv1 = ME.MinkowskiConvolution(
            in_channels=num_filters,
            out_channels=num_filters*2,
            kernel_size=3,
            stride=2,
            bias=True,
            dimension=3)

        self.res1 = IR_Block(num_filters*2)

        self.conv2 = ME.MinkowskiConvolution(
            in_channels=num_filters*2,
            out_channels=num_filters*4,
            kernel_size=3,
            stride=2,
            bias=True,
            dimension=3)

        self.res2 = IR_Block(num_filters*4)

        self.conv3 = ME.MinkowskiConvolution(
            in_channels=num_filters*4,
            out_channels=latent_channels,
            kernel_size=1,
            stride=1,
            bias=False,
            dimension=3)

        self.relu = ME.MinkowskiReLU(inplace=True)
        
    def forward(self, indata, return_intermediary=False):

        intermediary_tensors_list = []
        intermediary_tensors_list.append(indata)
        outdata = self.res0(self.relu(self.conv0(indata)))
        intermediary_tensors_list.append(outdata)
        outdata = self.res1(self.relu(self.conv1(outdata)))
        intermediary_tensors_list.append(outdata)
        outdata = self.res2(self.relu(self.conv2(outdata)))
        outdata = self.conv3(outdata)

        if return_intermediary:
            return (outdata, intermediary_tensors_list)
        else:
            return outdata


class SynthesisTransform(nn.Module):
    """The synthesis transform."""

    def __init__(self, num_filters, inout_channels, latent_channels):
        super().__init__()

        self.conv0 = ME.MinkowskiGenerativeConvolutionTranspose(
            in_channels=latent_channels,
            out_channels=num_filters*4,
            kernel_size=2,
            stride=2,
            bias=True,
            dimension=3)

        self.res0 = IR_Block(num_filters*4)

        self.conv1 = ME.MinkowskiGenerativeConvolutionTranspose(
            in_channels=num_filters*4,
            out_channels=num_filters*2,
            kernel_size=2,
            stride=2,
            bias=True,
            dimension=3)

        self.res1 = IR_Block(num_filters*2)

        self.conv2 = ME.MinkowskiGenerativeConvolutionTranspose(
            in_channels=num_filters*2,
            out_channels=num_filters,
            kernel_size=2,
            stride=2,
            bias=True,
            dimension=3)

        self.res2 = IR_Block(num_filters)

        self.conv3 = ME.MinkowskiConvolution(
            in_channels=num_filters,
            out_channels=inout_channels,
            kernel_size=1,
            stride=1,
            bias=True, #True
            dimension=3)

        self.relu = ME.MinkowskiReLU(inplace=True)
        self.sigmoid = ME.MinkowskiSigmoid()

    def forward(self, indata):
        
        outdata = self.res0(self.relu(self.conv0(indata)))
        outdata = self.res1(self.relu(self.conv1(outdata)))
        outdata = self.res2(self.relu(self.conv2(outdata)))
        outdata = self.sigmoid(self.conv3(outdata))

        return outdata
    

class SynthesisTransformPruning(nn.Module):
    """The synthesis transform with classification and pruning layers."""

    def __init__(self, num_filters, inout_channels):
        super().__init__()

        self.conv0 = ME.MinkowskiGenerativeConvolutionTranspose(
            in_channels=num_filters*4,
            out_channels=num_filters*4,
            kernel_size=2,
            stride=2,
            bias=True,
            dimension=3)

        self.res0 = IR_Block(num_filters*4)

        self.conv_classification0 = ME.MinkowskiConvolution(
            in_channels=num_filters*4,
            out_channels=1,
            kernel_size=3,
            stride=1,
            bias=True,
            dimension=3)

        self.conv1 = ME.MinkowskiGenerativeConvolutionTranspose(
            in_channels=num_filters*4,
            out_channels=num_filters*2,
            kernel_size=2,
            stride=2,
            bias=True,
            dimension=3)

        self.res1 = IR_Block(num_filters*2)

        self.conv_classification1 = ME.MinkowskiConvolution(
            in_channels=num_filters*2,
            out_channels=1,
            kernel_size=3,
            stride=1,
            bias=True,
            dimension=3)

        self.conv2 = ME.MinkowskiGenerativeConvolutionTranspose(
            in_channels=num_filters*2,
            out_channels=num_filters,
            kernel_size=2,
            stride=2,
            bias=True,
            dimension=3)

        self.res2 = IR_Block(num_filters)

        self.conv_classification2 = ME.MinkowskiConvolution(
            in_channels=num_filters,
            out_channels=1,
            kernel_size=3,
            stride=1,
            bias=True,
            dimension=3)


        self.conv3 = ME.MinkowskiConvolution(
            in_channels=num_filters,
            out_channels=inout_channels,
            kernel_size=1,
            stride=1,
            bias=True, 
            dimension=3)

        self.relu = ME.MinkowskiReLU(inplace=True)
        self.sigmoid = ME.MinkowskiSigmoid()
        self.pruning = ME.MinkowskiPruning()

    def _prune_voxels(self, data, data_cls, k, ground_truth_coordinates, is_training):
        mask_topk = sparse_utils.istopk(data_cls, k)
        if is_training: 
            assert ground_truth_coordinates is not None
            mask_true = sparse_utils.isin(data_cls.C, ground_truth_coordinates)
            mask = mask_topk + mask_true
        else: 
            mask = mask_topk
        data_pruned = self.pruning(data, mask.to(data.device))

        return data_pruned

    def forward(self, indata, num_points_list, coordinates_list, is_training):

        outdata_classification_list = []

        outdata = self.res0(self.relu(self.conv0(indata)))
        outdata_classification0 = self.sigmoid(self.conv_classification0(outdata))
        outdata = self._prune_voxels(outdata, outdata_classification0, num_points_list[2], coordinates_list[2], is_training)
        outdata = self.res1(self.relu(self.conv1(outdata)))
        outdata_classification1 = self.sigmoid(self.conv_classification1(outdata))
        outdata = self._prune_voxels(outdata, outdata_classification1, num_points_list[1], coordinates_list[1], is_training)
        outdata = self.res2(self.relu(self.conv2(outdata)))
        outdata_classification2 = self.sigmoid(self.conv_classification2(outdata))

        if is_training:
            outdata_classification_list = [outdata_classification2, outdata_classification1, outdata_classification0]
            return outdata_classification_list
        else:
            return outdata_classification2


class HyperAnalysisTransform(nn.Module):
    """The analysis transform for the entropy model parameters."""

    def __init__(self, num_filters, latent_channels):
        super().__init__()

        self.conv0 = ME.MinkowskiConvolution(
            in_channels=latent_channels,
            out_channels=latent_channels,  # num_filters,
            kernel_size=3,
            stride=1,
            bias=True,
            dimension=3)

        self.conv1 = ME.MinkowskiConvolution(
            in_channels=latent_channels,  # num_filters,
            out_channels=latent_channels,  # num_filters,
            kernel_size=3,
            stride=2,
            bias=True,
            dimension=3)

        self.conv2 = ME.MinkowskiConvolution(
            in_channels=latent_channels,  # num_filters,
            out_channels=latent_channels,  # num_filters,
            kernel_size=3,
            stride=2,
            bias=False,
            dimension=3)

        self.relu = ME.MinkowskiReLU(inplace=True)

    def forward(self, indata):

        outdata =  self.relu(self.conv0(indata))
        outdata =  self.relu(self.conv1(outdata))
        outdata =  self.conv2(outdata)

        return outdata


class HyperSynthesisTransform(nn.Module):
    """The synthesis transform for the entropy model parameters."""

    def __init__(self, num_filters, latent_channels):
        super().__init__()

        self.conv0 = ME.MinkowskiGenerativeConvolutionTranspose(
            in_channels=latent_channels,  # num_filters,
            out_channels=latent_channels,  # num_filters,
            kernel_size=2,
            stride=2,
            bias=True,
            dimension=3)

        self.conv1 = ME.MinkowskiGenerativeConvolutionTranspose(
            in_channels=latent_channels,  # num_filters,
            out_channels=latent_channels,  # num_filters,  # (num_filters*3)//2,
            kernel_size=2,
            stride=2,
            bias=True,
            dimension=3)

        self.conv2 = ME.MinkowskiConvolution(
            in_channels=latent_channels,  # num_filters,  # (num_filters*3)//2,
            out_channels=latent_channels,  # num_filters*2,
            kernel_size=3,
            stride=1,
            bias=True,
            dimension=3)

        self.relu = ME.MinkowskiReLU(inplace=True)

        self.output_precision_for_the_module = 7
        self.sigma_bitdepth = 16


    def forward(self, indata):

        outdata =  self.relu(self.conv0(indata))
        outdata =  self.relu(self.conv1(outdata))
        outdata =  self.conv2(outdata)

        return outdata
    

class HyperSynthesisTransformInt(nn.Module):
    """The synthesis transform for the entropy model parameters."""

    def __init__(self, num_filters, latent_channels):
        super().__init__()

        self.conv0 = SparseConvTranspose3di(
            in_channels=latent_channels,  # num_filters,
            out_channels=latent_channels,  # num_filters,
            kernel_size=2,
            stride=2,
            bias=True,
            dimension=3)

        self.conv1 = SparseConvTranspose3di(
            in_channels=latent_channels,  # num_filters,
            out_channels=latent_channels,  # num_filters,  # (num_filters*3)//2,
            kernel_size=2,
            stride=2,
            bias=True,
            dimension=3)

        self.conv2 = SparseConv3di(
            in_channels=latent_channels,  # num_filters,  # (num_filters*3)//2,
            out_channels=latent_channels,  # num_filters*2,
            kernel_size=3,
            stride=1,
            bias=True,
            dimension=3)

        self.relu = ME.MinkowskiReLU(inplace=True)

        self.output_precision_for_the_module = 7
        self.sigma_bitdepth = 16


    def forward(self, indata, is_integer_pipeline=False):

        # is_integer_pipeline  = indata.dtype in [torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8]
        emulate_quantization = is_integer_pipeline and (not self.conv2.is_quantized)

        outdata =  self.relu(self.conv0(indata))
        outdata =  self.relu(self.conv1(outdata))
        outdata =  self.conv2(outdata)

        outdata_F = outdata.F

        if emulate_quantization:
            outdata_F = ( outdata_F * pow(2, self.output_precision_for_the_module) ).round().to(torch.int32) #support of non-quantized models
               
        if is_integer_pipeline:
            outdata_F = outdata_F.clamp(-2 ** (self.sigma_bitdepth - 1), (2 ** (self.sigma_bitdepth - 1)) - 1)

            outdata_F = (outdata_F.to(torch.float64) / pow(2, self.output_precision_for_the_module)).to(torch.float32)

        outdata = ME.SparseTensor(outdata_F, tensor_stride=outdata.tensor_stride, device = outdata.device, coordinate_map_key=outdata.coordinate_map_key, coordinate_manager=outdata.coordinate_manager)

        return outdata


SCALES_MIN = 0.01
SCALES_MAX = 256.
SCALES_LEVELS = 64


def get_scale_table(min=SCALES_MIN, max=SCALES_MAX, levels=SCALES_LEVELS):
    return torch.exp(torch.linspace(torch.log(torch.tensor(min)), torch.log(torch.tensor(max)), levels))


class CodingModel(nn.Module):
    """Main model class."""

    def __init__(self, num_filters, inout_channels, latent_channels, with_pruning=False):
        super().__init__()
        self.analysis_transform = AnalysisTransform(num_filters, inout_channels, latent_channels)
        self._with_pruning = with_pruning
        if with_pruning:
            self.synthesis_transform = SynthesisTransformPruning(num_filters, inout_channels)
        else:
            self.synthesis_transform = SynthesisTransform(num_filters, inout_channels, latent_channels)
        self.hyper_analysis_transform = HyperAnalysisTransform(num_filters*4, latent_channels)
        self.hyper_synthesis_transform_means = HyperSynthesisTransform(num_filters*4, latent_channels)
        self.hyper_synthesis_transform_scales = HyperSynthesisTransformInt(num_filters*4, latent_channels)

        self.entropy_bottleneck = EntropyBottleneck(latent_channels)  # num_filters*4)
        self.gaussian_conditional = GaussianConditional(None)

        self.residual_coder = ResidualCoder()

    def aux_loss(self):
        """Return the aggregated loss over the auxiliary entropy bottleneck
        module(s).
        """
        aux_loss = sum(
            m.loss() for m in self.modules() if isinstance(m, EntropyBottleneck)
        )
        return aux_loss

    def forward(self, x):
        y = self.analysis_transform(x, self._with_pruning)
        if self._with_pruning:
            y, intermediary_tensors_list = y
        z = self.hyper_analysis_transform(y)

        z_hat_features, side_bits = self.entropy_bottleneck(z.features)
        z_hat = ME.SparseTensor(z_hat_features, tensor_stride=z.tensor_stride, device = z.device, coordinate_map_key=z.coordinate_map_key, coordinate_manager=z.coordinate_manager)
        
        means = self.hyper_synthesis_transform_means(z_hat)
        means_f = sparse_utils.transfer_features(y.C, means.C, means.F)

        scales = self.hyper_synthesis_transform_scales(z_hat)
        scales_f = sparse_utils.transfer_features(y.C, scales.C, scales.F)

        y_hat_features, bits = self.gaussian_conditional(y.features, scales_f, means=means_f)
        y_hat = ME.SparseTensor(y_hat_features, tensor_stride=y.tensor_stride, device = y.device, coordinate_map_key=y.coordinate_map_key, coordinate_manager=y.coordinate_manager)

        likelihoods = {"y": bits, "z": side_bits}

        if self._with_pruning:

            num_points_list = [[batch_element.shape[0] for batch_element in intermediary_tensor.decomposed_coordinates] \
                    for intermediary_tensor in intermediary_tensors_list]
            coordinates_list = [x.C for x in intermediary_tensors_list]
            x_hat_classification_list = self.synthesis_transform(y_hat, num_points_list, coordinates_list, is_training=True)

            return {
                "x_hat_classification_list": x_hat_classification_list,
                "coordinates_list": coordinates_list, 
                "likelihoods": likelihoods,
            }

        else:
            x_hat = self.synthesis_transform(y_hat)

            return {
                "x_hat": x_hat,
                "likelihoods": likelihoods,
            }

    def load_state_dict(self, state_dict, *args, **kwargs):
        update_registered_buffers(
            self.gaussian_conditional,
            "gaussian_conditional",
            ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
            state_dict,
        )
        update_registered_buffers(
            self.entropy_bottleneck,
            "entropy_bottleneck",
            ["_quantized_cdf", "_offset", "_cdf_length"],
            state_dict,
        )
        super().load_state_dict(state_dict, *args, **kwargs)

    @classmethod
    def from_state_dict(cls, state_dict):
        """Return a new model instance from `state_dict`."""
        N = state_dict["g_a.0.weight"].size(0)
        M = state_dict["g_a.6.weight"].size(0)
        net = cls(N, M)
        net.load_state_dict(state_dict)
        return net

    def update(self, scale_table=None, force=False):
        """Updates the entropy bottleneck(s) CDF values.

        Needs to be called once after training to be able to later perform the
        evaluation with an actual entropy coder.

        Args:
            force (bool): overwrite previous values (default: False)

        Returns:
            updated (bool): True if one of the EntropyBottlenecks was updated.

        """
        updated = False
        for m in self.children():
            if not isinstance(m, EntropyBottleneck):
                continue
            rv = m.update(force=force)
            updated |= rv

        if scale_table is None:
            scale_table = get_scale_table()
            
        updated |= self.gaussian_conditional.update_scale_table(scale_table, force=force)
        return updated

    def compress(self, x, q_step=1, is_integer_pipeline=False):
        """Compresses a 3D PC block."""
        y = self.analysis_transform(x, self._with_pruning)
        if self._with_pruning:
            y, intermediary_tensors_list = y
        # Obtains y and sort it according to its coordinates
        y = y / q_step
        y = sparse_utils.sort_sparse_tensor(y)
        # Obtains z and sort it according to its coordinates
        z = self.hyper_analysis_transform(y)
        z = sparse_utils.sort_sparse_tensor(z)
        # Reshape z to go into entropy bottleneck and compress it
        z_features_reshaped = torch.permute(torch.unsqueeze(z.F, 0), (0, 2, 1))
        z_shape = z_features_reshaped.shape
        side_string = self.entropy_bottleneck.compress(z_features_reshaped)
        # Decomopress z_hat to obtain mean and scale of y            
        z_hat_features = self.entropy_bottleneck.decompress(side_string, z_shape[2:])
        z_hat_features = torch.permute(torch.squeeze(z_hat_features, 0), (1,0))
        z_hat = ME.SparseTensor(z_hat_features, z.coordinates, tensor_stride=z.tensor_stride, device = z.device)
        means = self.hyper_synthesis_transform_means(z_hat)
        scales = self.hyper_synthesis_transform_scales(z_hat, is_integer_pipeline=is_integer_pipeline)
        # Separate mean and scale
        means_f = sparse_utils.transfer_features(y.C, means.C, means.F)
        scales_f = sparse_utils.transfer_features(y.C, scales.C, scales.F)
        indexes = self.gaussian_conditional.build_indexes(scales_f)
        # Reshapes tensors that go to entropy bottlenexk
        means_f = torch.permute(torch.unsqueeze(means_f, 0), (0, 2, 1))
        indexes = torch.permute(torch.unsqueeze(indexes, 0), (0, 2, 1))
        y_features_reshaped = torch.permute(torch.unsqueeze(y.F, 0), (0, 2, 1))
        # Compress main bitstream
        string = self.gaussian_conditional.compress(y_features_reshaped, indexes, means=means_f)

        return_dict = {"strings": [string, side_string], "coordinates": y.C}

        if self._with_pruning:
            # If pruning is used, add number of points of each intermediary tensor
            num_points_list = [1, 1, 1]
            for idx, intermediary_tensor in enumerate(intermediary_tensors_list):
                try:
                    num_points_list[idx] = [batch_element.shape[0] for batch_element in intermediary_tensor.decomposed_coordinates]
                except:
                    if idx == 0:
                        num_points_list[idx] = list([1])
                    else:
                        num_points_list[idx] = list(np.ones_like(num_points_list[0]))
            # num_points_list = [[batch_element.shape[0] for batch_element in intermediary_tensor.decomposed_coordinates] \
            #     for intermediary_tensor in intermediary_tensors_list]
            return_dict["num_points_list"] = num_points_list

        return return_dict

    def decompress(self, strings, q_step, coords, num_points_list=None, is_integer_pipeline=False):
        """Decompresses a 3D PC block."""
        assert isinstance(strings, list) and len(strings) in [2, 3]

        device = q_step.device

        y_c = coords
        # Sort coordinates of y
        torch_indices_sort = torch.argsort(sparse_utils.array2vector(y_c, y_c.max() + 1))
        y_c = y_c[torch_indices_sort]
        # Obtain coordinates of z by downsampling coordinates of y
        # z_c = ME.utils.sparse_quantize(y_c, quantization_size=32) * 32
        z_c = ME.utils.sparse_quantize(y_c.cpu(), quantization_size=32).to(device) * 32
        # Sort coordinates of z
        indices_sort = torch.argsort(sparse_utils.array2vector(z_c, z_c.max()+1))
        z_c = z_c[indices_sort]
        # Decompress features and obtain z_hat
        z_hat_features = self.entropy_bottleneck.decompress(strings[1], z_c.size()[0:1])
        z_hat_features = torch.permute(torch.squeeze(z_hat_features, 0), (1,0))
        z_hat = ME.SparseTensor(z_hat_features, z_c, tensor_stride=32, device = device)
        # Obtain mean and scale from z_hat
        means = self.hyper_synthesis_transform_means(z_hat)
        scales = self.hyper_synthesis_transform_scales(z_hat, is_integer_pipeline=is_integer_pipeline)
        means_f = sparse_utils.transfer_features(y_c, means.C, means.F)
        scales_f = sparse_utils.transfer_features(y_c, scales.C, scales.F)
        indexes = self.gaussian_conditional.build_indexes(scales_f)
        # Decompress main bitstream 
        means_f = torch.permute(torch.unsqueeze(means_f, 0), (0, 2, 1))
        indexes = torch.permute(torch.unsqueeze(indexes, 0), (0, 2, 1))
        y_hat_features = self.gaussian_conditional.decompress(
            strings[0], indexes, means=means_f
        )

        y_res_f = y_hat_features - means_f
        y_res_f = torch.permute(torch.squeeze(y_res_f, 0), (1,0))

        # Reshape features of y_hat to original shape
        y_hat_features = torch.permute(torch.squeeze(y_hat_features, 0), (1,0))
        y_hat = ME.SparseTensor(y_hat_features, y_c, tensor_stride=8, device = device)

        y_res = ME.SparseTensor(y_res_f, y_c, tensor_stride=8, device = device)

        return_dict = {"y_hat": y_hat, "y_res_hat": y_res, "z_hat": z_hat}
        
        y_hat = y_hat * q_step
        
        if self._with_pruning:
            x_hat = self.synthesis_transform(y_hat, num_points_list, [None, None, None], is_training=False)
        else:
            x_hat = self.synthesis_transform(y_hat)

        if len(strings) == 3:
            # With residual lossless encoding

            mask = self.residual_coder.decompress(strings[2], x_hat.F).to(bool)
            x_c = x_hat.C[mask]
            x_f = x_hat.F[mask]
            x = ME.SparseTensor(x_f, x_c)

            return_dict["x_hat"] = x
        else:
            # Without residual lossless encoding
            x_hat = ME.SparseTensor(torch.clamp(x_hat.F, 0, 1), coordinate_map_key=x_hat.coordinate_map_key, coordinate_manager=x_hat.coordinate_manager, device = x_hat.device)
        
            return_dict["x_hat"] = x_hat

        return return_dict
        
    def compress_residual(self, mask: torch.Tensor, x_hat_f: torch.Tensor, strings: list):
        """Compress a block losslessly using information from decompressed block"""

        residual_bitstream = self.residual_coder.compress(mask, x_hat_f)
        strings.append(residual_bitstream)
        return strings
