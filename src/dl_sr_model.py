import torch
import torch.nn as nn
import torch.nn.functional as F

import MinkowskiEngine as ME


class IR_Block(nn.Module):

    def __init__(self, num_filters):
        super().__init__()

        self.conv_a1 = ME.MinkowskiConvolution(
            in_channels=num_filters,
            out_channels=num_filters//4,
            kernel_size=3,
            stride=1,
            bias=True,
            dimension=3)
        self.conv_a2 = ME.MinkowskiConvolution(
            in_channels=num_filters//4,
            out_channels=num_filters//2,
            kernel_size=3,
            stride=1,
            bias=True,
            dimension=3)

        self.conv_b1 = ME.MinkowskiConvolution(
            in_channels=num_filters,
            out_channels=num_filters//4,
            kernel_size=1,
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
        self.conv_b3 = ME.MinkowskiConvolution(
            in_channels=num_filters//4,
            out_channels=num_filters//2,
            kernel_size=1,
            stride=1,
            bias=True,
            dimension=3)

        self.relu = ME.MinkowskiReLU(inplace=True)

    def forward(self, indata):

        branch1 = self.relu(self.conv_a1(indata))
        branch1 = self.relu(self.conv_a2(branch1))

        branch2 = self.relu(self.conv_b1(indata))
        branch2 = self.relu(self.conv_b2(branch2))
        branch2 = self.relu(self.conv_b3(branch2))

        branches = (branch1, branch2)

        out = indata + ME.cat(branches)
        
        return out


class IRN(nn.Module):

    def __init__(self, num_filters):
        super().__init__()

        self.ir_block1 = IR_Block(num_filters)
        self.ir_block2 = IR_Block(num_filters)
        self.ir_block3 = IR_Block(num_filters)
        
    def forward(self, indata):

        outdata = self.ir_block1(indata)
        outdata = self.ir_block2(outdata)
        outdata = self.ir_block3(outdata)

        return outdata


class SR_Model(nn.Module):

    def __init__(self, num_filters, inout_channels, final_kernel=3):
        super().__init__()

        # Input Convolution (Features)
        self.convin = ME.MinkowskiConvolution(in_channels=inout_channels, out_channels=num_filters, kernel_size=3, stride=1, bias=True, dimension=3)

        # Downsampling No.1
        self.conv1d = ME.MinkowskiConvolution(in_channels=num_filters, out_channels=num_filters, kernel_size=3, stride=2, bias=True, dimension=3)
        # IRN No.1
        self.irn1 = IRN(num_filters)
        # Downsampling No.2
        self.conv2d = ME.MinkowskiConvolution(in_channels=num_filters, out_channels=num_filters*2, kernel_size=3, stride=2, bias=True, dimension=3)
        # IRN No.2
        self.irn2 = IRN(num_filters*2)
        # Downsampling No.3
        self.conv3d = ME.MinkowskiConvolution(in_channels=num_filters*2, out_channels=num_filters*4, kernel_size=3, stride=2, bias=True, dimension=3)
        # IRN No.3
        self.irn3 = IRN(num_filters*4)
        # Downsampling No.4
        self.conv4d = ME.MinkowskiConvolution(in_channels=num_filters*4, out_channels=num_filters*8, kernel_size=3, stride=2, bias=True, dimension=3)
        # IRN No.4
        self.irn4 = IRN(num_filters*8)
        # Downsampling No.5
        self.conv5d = ME.MinkowskiConvolution(in_channels=num_filters*8, out_channels=num_filters*8, kernel_size=3, stride=2, bias=True, dimension=3)
        # IRN No.5
        self.irn5 = IRN(num_filters*8)

        ######### BOTTLENECK #########

        # Upsampling No.1
        self.conv1u = ME.MinkowskiConvolutionTranspose(in_channels=num_filters*8, out_channels=num_filters*8, kernel_size=3, stride=2, bias=True, dimension=3)
        # IRN No.6
        self.irn6 = IRN(num_filters*16)
        # Reduction Conv. No.1
        self.conv_red1 = ME.MinkowskiConvolution(in_channels=num_filters*16, out_channels=num_filters*8, kernel_size=3, stride=1, bias=True, dimension=3)
        # Upsampling No.2
        self.conv2u = ME.MinkowskiConvolutionTranspose(in_channels=num_filters*8, out_channels=num_filters*4, kernel_size=3, stride=2, bias=True, dimension=3)
        # IRN No.7
        self.irn7 = IRN(num_filters*8)
        # Reduction Conv. No.2
        self.conv_red2 = ME.MinkowskiConvolution(in_channels=num_filters*8, out_channels=num_filters*4, kernel_size=3, stride=1, bias=True, dimension=3)
        # Upsampling No.3
        self.conv3u = ME.MinkowskiConvolutionTranspose(in_channels=num_filters*4, out_channels=num_filters*2, kernel_size=3, stride=2, bias=True, dimension=3)
        # IRN No.8
        self.irn8 = IRN(num_filters*4)
        # Reduction Conv. No.3
        self.conv_red3 = ME.MinkowskiConvolution(in_channels=num_filters*4, out_channels=num_filters*2, kernel_size=3, stride=1, bias=True, dimension=3)
        # Upsampling No.4
        self.conv4u = ME.MinkowskiConvolutionTranspose(in_channels=num_filters*2, out_channels=num_filters, kernel_size=3, stride=2, bias=True, dimension=3)
        # IRN No.9
        self.irn9 = IRN(num_filters*2)
        # Reduction Conv. No.4
        self.conv_red4 = ME.MinkowskiConvolution(in_channels=num_filters*2, out_channels=num_filters, kernel_size=3, stride=1, bias=True, dimension=3)
        # Upsampling No.5
        self.conv5u = ME.MinkowskiConvolutionTranspose(in_channels=num_filters, out_channels=num_filters, kernel_size=final_kernel, stride=2, bias=True, expand_coordinates=True, dimension=3)
        # IRN No.10
        self.irn10 = IRN(num_filters)
        # Reduction Conv. No.5
        self.conv_red5 = ME.MinkowskiConvolution(in_channels=num_filters, out_channels=num_filters, kernel_size=3, stride=1, bias=True, dimension=3)

        # Output Convolution (Probabilities)
        self.convout = ME.MinkowskiConvolution(in_channels=num_filters, out_channels=inout_channels, kernel_size=3, stride=1, bias=True, dimension=3)

        self.relu = ME.MinkowskiReLU(inplace=True)
        self.sigmoid = ME.MinkowskiSigmoid()
    
     
    def forward(self, data):
        
        # Process Input (Input -> features)
        out0 = self.relu(self.convin(data))
        
        # Downsampling 1
        out1d = self.relu(self.conv1d(out0))
        # IRN 1
        outirn1d = self.irn1(out1d)
        # Downsampling 2
        out2d = self.relu(self.conv2d(outirn1d))
        # IRN 2
        outirn2d = self.irn2(out2d)
        # Downsampling 3
        out3d = self.relu(self.conv3d(outirn2d))
        # IRN 3
        outirn3d = self.irn3(out3d)
        # Downsampling 4
        out4d = self.relu(self.conv4d(outirn3d))
        # IRN 4
        outirn4d = self.irn4(out4d)
        # Downsampling 5relu
        out5d = self.relu(self.conv5d(outirn4d))
        # IRN 5
        outirn5d = self.irn5(out5d)

        ##### Bottleneck Here #####

        # Upsampling 1
        out1u = self.relu(self.conv1u(outirn5d))
        out1u = ME.cat(out1u, outirn4d)
        # IRN 6
        outirn1u = self.irn6(out1u)
        # Reduction Layer 1 to (reduce channels from concat)
        out_red1 = self.relu(self.conv_red1(outirn1u))
        # Upsampling 2
        out2u = self.relu(self.conv2u(out_red1))
        out2u = ME.cat(out2u, outirn3d)
        # IRN 7
        outirn2u = self.irn7(out2u)
        # Reduction Layer 2
        out_red2 = self.relu(self.conv_red2(outirn2u))
        # Upsampling 3
        out3u = self.relu(self.conv3u(out_red2))
        out3u = ME.cat(out3u, outirn2d)
        # IRN 8
        outirn3u = self.irn8(out3u)
        # Reduction Layer 3
        out_red3 = self.relu(self.conv_red3(outirn3u))
        # Upsampling 4
        out4u = self.relu(self.conv4u(out_red3))
        out4u = ME.cat(out4u, outirn1d)
        # IRN 9
        outirn4u = self.irn9(out4u)
        # Reduction Layer 4
        out_red4 = self.relu(self.conv_red4(outirn4u))
        # Upsampling 5
        out5u = self.relu(self.conv5u(out_red4))
        out5u = out5u + out0  # ME.cat(out5u, out0)
        # IRN 10
        outirn5u = self.irn10(out5u)
        # Reduction Layer 5
        out_red5 = self.relu(self.conv_red5(outirn5u))

        # Process Output (features -> probabilities)
        out = self.sigmoid(self.convout(out_red5))

        return out

