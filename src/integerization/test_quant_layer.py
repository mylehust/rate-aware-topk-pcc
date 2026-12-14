from conv_quant_layers import SparseConv3di, SparseConvTranspose3di, TestConv, TestConvT
import MinkowskiEngine as ME
import torch
import torch.nn as nn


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


device = "cuda"

conv = SparseConv3di(64, 128, 3)
conv_t = SparseConvTranspose3di(64, 128, 3)

print("in channels: 64, out channels: 128, kernel size: 3")
print()

print("Shape weight sparse conv", conv.kernel.shape)
print("Shape weight sparse transposed conv", conv_t.kernel.shape)
print()

print("Shape of the ith channel")
print(conv._get_weights_of_ith_channel(0).shape)
print(conv_t._get_weights_of_ith_channel(0).shape)

# this looks like cheating but the same happens in jpeg-ai as they forgot to
# add the num_output_channels argument to ConvIntegerBase and thus the
# per_channel_shift is always initialized to a tensor with only one value
# (since the default value of num_output_channels is 1) and they they
# fix this by manually assigning per_channel_shift later in the function
# quantize_layer in src/codec/coding_tools/quantizetion_parameters/quantize_layer.py

conv.per_channel_shift = torch.zeros(128)
conv_t.per_channel_shift = torch.zeros(128)

print()
print("Shape of the per channel shift")
print(conv._get_per_channel_shift_for_weights().shape)
print(conv_t._get_per_channel_shift_for_weights().shape)

model_conv = TestConv().to(device)
model_conv_t = TestConvT().to(device)

model_conv.conv.is_quantized.fill_(True)
model_conv_t.conv.is_quantized.fill_(True)


#second models to load state dict to
model_conv_2 = TestConv().to(device)
model_conv_t_2 = TestConvT().to(device)

model_conv_2.conv.is_quantized.fill_(True)
model_conv_t_2.conv.is_quantized.fill_(True)

state_dict = model_conv.state_dict()
state_dict_t = model_conv_t.state_dict()

print()
print("State dict")
print(model_conv.state_dict().keys())
print(model_conv_t.state_dict().keys())

print("weights conv", model_conv.conv.kernel[0, 0, :5].data)
print("weights conv 2", model_conv_2.conv.kernel[0, 0, :5].data)
print("weights convt", model_conv_t.conv.kernel[0, 0, :5].data)
print("weights convt 2", model_conv_t_2.conv.kernel[0, 0, :5].data)

print("LOADING STATE DICT")
model_conv_2.load_state_dict(model_conv.state_dict())
model_conv_t_2.load_state_dict(model_conv_t.state_dict())
print("weights conv", model_conv.conv.kernel[0, 0, :5].data)
print("weights convt", model_conv_t.conv.kernel[0, 0, :5].data)
print()

print("Forward pass")
c = torch.randint(100, (10, 4)).int()
c[:, 0] = 0

f = torch.randint(100, (10, 64)).int()

tensor = ME.SparseTensor(f, c, device=device)
with torch.no_grad():
    print("foward conv", model_conv_2(tensor).F[0, :5])
    print("foward conv t", model_conv_t_2(tensor).F[0, :5])
