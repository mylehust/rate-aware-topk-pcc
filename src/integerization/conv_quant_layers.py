# The copyright in this software is being made available under the BSD
# License, included below. This software may be subject to other third party
# and contributor rights, including patent rights, and no such rights are
# granted under this license.
#
# Copyright (c) 2010-2022, ITU/ISO/IEC
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice,
# this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
# * Neither the name of the ITU/ISO/IEC nor the names of its contributors may
# be used to endorse or promote products derived from this software without
# specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
# BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF
# THE POSSIBILITY OF SUCH DAMAGE.

import torch
import torch.nn as nn
import MinkowskiEngine as ME 

def is_int_dtype(tensor):
    return tensor.dtype in [torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8]

def cast(x, dtype):

    x = ME.SparseTensor(
        features=x.F.to(dtype),
        coordinate_map_key=x.coordinate_map_key,
        coordinate_manager=x.coordinate_manager,
        tensor_stride=x.tensor_stride,
        device=x.device,
    )

    return x

def safe_clamp(x, min_val, max_val):

    x_f = x.F
    
    type_info = torch.iinfo(x_f.dtype)
    
    min_val = max(min_val, type_info.min)
    max_val = min(max_val, type_info.max)

    x_f = x_f - x_f.detach() + x_f.detach().clamp(min_val, max_val)
    
    x = ME.SparseTensor(
        features=x_f,
        coordinate_map_key=x.coordinate_map_key,
        coordinate_manager=x.coordinate_manager,
        tensor_stride=x.tensor_stride,
        device=x.device,
    )

    return x

class QuantParams( object ):
    def __init__(self, num_output_channels = 1):
        self.set_default_parameters()
        self.per_channel_shift = torch.zeros(num_output_channels, dtype=torch.int8)

    def set_default_parameters(self):
        self.in_bound          = 15
        self.cum_bound         = 31
        self.in_precision      = 0
        self.out_precision     = 0

class ConvIntegerBase(object):
    float_mantissa = 23  # float precision mantissa
    double_mantissa = 52  # double precision mantissa

    def __init__(self):
        self.register_buffer('is_quantized', torch.tensor([False]))
        quant_params = QuantParams()
        self._load_quant_params(quant_params)
        self.max_signal_value = (2**self.in_bound) - 1
        
    def _load_quant_params(self, quant_params):
        for key, value in quant_params.__dict__.items():
            if type(value) != torch.Tensor:
                self.__setattr__(key, value)
            else:
                self.__setattr__(key, value.clone())
    
    def _quant_params(self):
        quant_params = QuantParams()
        for key, value in quant_params.__dict__.items():
            if type(value) != torch.Tensor:
                quant_params.__setattr__(key, self.__getattribute__(key))
            else:
                quant_params.__setattr__(key, self.__getattribute__(key).clone())  
        return quant_params
        
    def forward(self, x_in):
        
        if not self.is_quantized:
            if is_int_dtype(x_in):
                x_in = cast(x_in, self.kernel.dtype)
            
            return self.base_conv_function(self, x_in)
        
        x_in = safe_clamp(cast(x_in, torch.int), -self.max_signal_value, self.max_signal_value)
        x_in = cast(x_in, self.pipeline_datatype)
        
        res = self.base_conv_function(self, x_in)
        res = cast(res, torch.int32)

        channel_shifts = self.per_channel_shift.unsqueeze(0).clone()
        channel_shifts += (-self.out_precision + self.in_precision)
        
        assert(res.dtype == torch.int32 and channel_shifts.dtype == torch.int8)

        res_F = torch.bitwise_right_shift(res.F, channel_shifts.to(res.device))
        res = ME.SparseTensor(
            features=res_F,
            coordinate_map_key=res.coordinate_map_key,
            coordinate_manager=res.coordinate_manager,
            tensor_stride=res.tensor_stride,
            device=res.device,
        )

        return res
    
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
      
        self._load_quant_params(state_dict[prefix+'quant_params'])
            
        self.max_signal_value = (2**self.in_bound) - 1
        self.pipeline_datatype = self._decide_pipeline_datatype()

        self.kernel.data = self.kernel.data.to(dtype=self.pipeline_datatype)
        if self.bias is not None:
            self.bias.data = self.bias.data.to(dtype=self.pipeline_datatype)
            
        self.per_channel_shift = self.per_channel_shift.to(device = self.kernel.device)
        
    def process_unexpected_keys( self, unexpected_keys, prefix ): 
        for key in ['per_channel_shift', 'quant_params', 'name', 'parent_name']:
            if prefix+key in unexpected_keys:
                unexpected_keys.remove(prefix+key)
       
    def state_dict(self, prefix):
        quant_params = self._quant_params()
        state_dict = {'quant_params': quant_params}
                
        return { prefix+key: value for key, value in state_dict.items() }
            
    def _decide_pipeline_datatype(self):
        accumulator_bd = self.cum_bound
        if accumulator_bd <= ConvIntegerBase.float_mantissa:
            pipeline_datatype = torch.float32
        elif accumulator_bd < ConvIntegerBase.double_mantissa:
            pipeline_datatype = torch.float64
        else:
            assert (not 'Accumulator bit depth is too big')
        
        # if 'cpu' in str(self.kernel.device) and isinstance(self, SparseConv3di): #TODO: Tim: find or implement convTransposed for CPU for int32 in future
        # pipeline_datatype = torch.int32

        return pipeline_datatype
                
    
class SparseConvTranspose3di(ConvIntegerBase, ME.MinkowskiGenerativeConvolutionTranspose):
    def __init__(self, *args, **kwargs):
        self.base_conv_function = ME.MinkowskiGenerativeConvolutionTranspose.forward
        ME.MinkowskiGenerativeConvolutionTranspose.__init__(self, *args, **kwargs)
        ConvIntegerBase.__init__(self)
        # for p in self.parameters():
        #     p.requires_grad = False

    def _get_weights_of_ith_channel(self, i):
        return self.kernel.data[:, :, i]

    def _get_per_channel_shift_for_weights(self):
        return self.per_channel_shift.view(1, 1, self.out_channels)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        ME.MinkowskiGenerativeConvolutionTranspose._load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        
        if state_dict.get(f'{prefix}is_quantized', False):
            ConvIntegerBase._load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
            
        self.process_unexpected_keys( unexpected_keys, prefix )

    def state_dict(self, destination=None, prefix='', keep_vars=False):
        state_dict_conv = ME.MinkowskiGenerativeConvolutionTranspose.state_dict(self, destination, prefix, keep_vars)
        
        if self.is_quantized:
            state_dict_quant = ConvIntegerBase.state_dict(self, prefix)
            state_dict_conv.update(state_dict_quant)
        
        return state_dict_conv
    
class SparseConv3di(ConvIntegerBase, ME.MinkowskiConvolution):
    def __init__(self, *args, **kwargs):
        self.base_conv_function = ME.MinkowskiConvolution.forward
        ME.MinkowskiConvolution.__init__(self, *args, **kwargs)
        ConvIntegerBase.__init__(self)
        # for p in self.parameters():
        #     p.requires_grad = False

    def _get_weights_of_ith_channel(self, i):
        #the kernel size in ME is (H*W*D) x in_channels x out_channels
        return self.kernel.data[:, :, i]

    def _get_per_channel_shift_for_weights(self):
        return self.per_channel_shift.view(1, 1, self.out_channels)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        ME.MinkowskiConvolution._load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        
        if state_dict.get(f'{prefix}is_quantized', False):
            ConvIntegerBase._load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
            
        self.process_unexpected_keys( unexpected_keys, prefix )

    def state_dict(self, destination=None, prefix='', keep_vars=False):
        state_dict_conv = ME.MinkowskiConvolution.state_dict(self, destination, prefix, keep_vars)
        
        if self.is_quantized:
            state_dict_quant = ConvIntegerBase.state_dict(self, prefix)
            state_dict_conv.update(state_dict_quant)

        return state_dict_conv


class TestConv(nn.Module):

    def __init__(self):

        super(TestConv, self).__init__()
        self.conv = SparseConv3di(64, 128, kernel_size=3, stride=1)

    def forward(self, x):
        return self.conv(x)

class TestConvT(nn.Module):

    def __init__(self):

        super(TestConvT, self).__init__()
        self.conv = SparseConvTranspose3di(64, 128, kernel_size=3, stride=1)

    def forward(self, x):
        return self.conv(x)

