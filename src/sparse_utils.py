# MIT License

# Copyright (c) 2021 Nanjing University

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# Code adapted from https://github.com/NJUVISION/PCGCv2/blob/master/data_utils.py
# "Multiscale Point Cloud Geometry Compression", DCC'21 (https://ieeexplore.ieee.org/document/9418789)

import torch
import os
import numpy as np
import MinkowskiEngine as ME
import subprocess


def transfer_features(target_coords, source_coords, source_feats):
    """Transfer features from source_coords to target_coords. For coordinates no present in target_coords, features are set to 0"""

    device = target_coords.device

    step = torch.max(target_coords.max(), source_coords.max()) + 1
    target_vec = array2vector(target_coords, step)
    source_vec = array2vector(source_coords, step)

    sorted_target_vec, index_target = torch.sort(target_vec)
    sorted_source_vec, index_source = torch.sort(source_vec)
    sorted_source_feats = source_feats[index_source]

    mask_target = torch.isin(sorted_target_vec, sorted_source_vec)
    mask_source = torch.isin(sorted_source_vec, sorted_target_vec)

    masked_index_target = index_target[mask_target]

    t_source_feats = torch.zeros(target_coords.shape[0], source_feats.shape[1], dtype=sorted_source_feats.dtype, device=device)
    t_source_feats[masked_index_target] = sorted_source_feats[mask_source]

    return t_source_feats


def compress_coordinates(coord, stream_dir):
    """Compress coordinates using G-PCC"""

    filename = os.path.split(stream_dir)[1]
    pc_filename = os.path.join(stream_dir, f"{filename}-coords.ply")
    write_ply_ascii_geo(pc_filename, coord.cpu().numpy())

    bin_filename = os.path.join(stream_dir, f"{filename}-coords.bin")

    gpcc_encode(pc_filename, bin_filename)

    with open(bin_filename, 'rb') as f:
        bitstream = f.read()

    os.remove(pc_filename)
    os.remove(bin_filename)

    return bitstream

def decompress_coordinates(bitstream, stream_dir):
    """Decompress coordinates using G-PCC"""

    filename = os.path.split(stream_dir)[1]
    bin_filename = os.path.join(stream_dir, f"{filename}-coords.bin")
    pc_filename = os.path.join(stream_dir, f"{filename}-coords.ply")

    with open(bin_filename, 'wb') as f:
        f.write(bitstream)

    gpcc_decode(bin_filename, pc_filename)
    pc = read_ply_ascii_geo(pc_filename)

    os.remove(pc_filename)
    os.remove(bin_filename)
    
    return pc

def array2vector(array, step):
    """ravel 2D array with multi-channel to one 1D vector by sum each channel with different step.
    """
    #array, step = array.long().cpu(), step.long().cpu() 
    array, step = array.long(), step.long() 
    vector = sum([array[:,i]*(step**i) for i in range(array.shape[-1])])

    return vector


def isin(data, ground_truth):
    """ Input data and ground_truth are torch tensor of shape [N, D].
    Returns a boolean vector of the same length as `data` that is True
    where an element of `data` is in `ground_truth` and False otherwise.
    """
    step = torch.max(data.max(), ground_truth.max()) + 1
    data = array2vector(data, step)
    ground_truth = array2vector(ground_truth, step)
    mask = torch.isin(data, ground_truth)

    return mask

def sort_sparse_tensor(sparse_tensor):
    """ Sort points in sparse tensor according to their coordinates.
    """
    indices_sort = torch.argsort(array2vector(sparse_tensor.C, 
                                           sparse_tensor.C.max()+1))
    sparse_tensor_sort = ME.SparseTensor(features=sparse_tensor.F[indices_sort], 
                                         coordinates=sparse_tensor.C[indices_sort],
                                         tensor_stride=sparse_tensor.tensor_stride[0], 
                                         device=sparse_tensor.device)

    return sparse_tensor_sort


def collate_pointcloud_fn(list_data):
    """Function to collate point cloud block represented as sparse tensors used by dataloader"""

    new_list_data = []
    num_removed = 0
    for data in list_data:
        if data is not None:
            new_list_data.append(data['blk_in'])
        else:
            num_removed += 1
    list_data = new_list_data
    if len(list_data) == 0:
        raise ValueError('No data in the batch')
    coords, feats = list(zip(*list_data))
    coords_batch, feats_batch = ME.utils.sparse_collate(coords, feats)

    return coords_batch, feats_batch


def collate_pc_name_fn(list_data):
    """Function to collate point cloud block represented as sparse tensors used by dataloader"""

    new_list_data = []
    list_name = []
    num_removed = 0
    for data in list_data:
        if data is not None:
            new_list_data.append(data['blk_in'])
            list_name.append(data['filename'])
        else:
            num_removed += 1
    if len(new_list_data) == 0:
        raise ValueError('No data in the batch')
    
    coords, feats = list(zip(*new_list_data))
    coords_batch, feats_batch = ME.utils.sparse_collate(coords, feats)

    return coords_batch, feats_batch, list_name


def collate_pointcloud_fn_sr(list_data):

    list_data_in = []
    list_data_out = []
    num_removed = 0
    for data in list_data:
        if data is not None:
            list_data_in.append(data['blk_in'])
            list_data_out.append(data['blk_out'])
        else:
            num_removed += 1
    if len(list_data_in) == 0:
        raise ValueError('No data in the batch')
    
    coords_in, feats_in = list(zip(*list_data_in))
    coords_out, feats_out = list(zip(*list_data_out))

    coords_batch_in, feats_batch_in = ME.utils.sparse_collate(coords_in, feats_in)
    coords_batch_out, feats_batch_out = ME.utils.sparse_collate(coords_out, feats_out)

    return coords_batch_in, feats_batch_in, coords_batch_out, feats_batch_out



def gpcc_encode(filedir, bin_dir, show=False):
    """Compress point cloud losslessly using MPEG G-PCCv21. 
    You can download and install TMC13 from 
    http://mpegx.int-evry.fr/software/MPEG/PCC/TM/mpeg-pcc-tmc13
    """
    gpcc_dir = os.path.join(os.path.dirname(__file__), '../3rd_party/g-pcc')

    subp=subprocess.Popen(gpcc_dir+'/tmc3'+ 
                            ' --mode=0' + 
                            ' --positionQuantizationScale=1' + 
                            ' --trisoupNodeSizeLog2=0' + 
                            # ' --mergeDuplicatedPoints=0'
                            ' --neighbourAvailBoundaryLog2=8' + 
                            ' --intra_pred_max_node_size_log2=6' + 
                            ' --inferredDirectCodingMode=1' + 
                            ' --maxNumQtBtBeforeOt=4' +
                            ' --minQtbtSizeLog2=0' +
                            ' --planarEnabled=1' + 
                            ' --planarModeIdcmUse=0' +
                            ' --uncompressedDataPath='+filedir + 
                            ' --compressedStreamPath='+bin_dir, 
                            shell=True, stdout=subprocess.PIPE)
    c=subp.stdout.readline()
    while c:
        if show: print(c)
        c=subp.stdout.readline()
    
    return 

def gpcc_decode(bin_dir, rec_dir, show=False):
    """Decodes G-PCC compressed point cloud using tmc3 binary"""

    gpcc_dir = os.path.join(os.path.dirname(__file__), '../3rd_party/g-pcc')

    subp=subprocess.Popen(gpcc_dir+'/tmc3'+ 
                            ' --mode=1'+ 
                            ' --compressedStreamPath='+bin_dir+ 
                            ' --reconstructedDataPath='+rec_dir+
                            ' --outputBinaryPly=0'
                          ,
                            shell=True, stdout=subprocess.PIPE)
    c=subp.stdout.readline()
    while c:
        if show: print(c)      
        c=subp.stdout.readline()
    
    return

def write_ply_ascii_geo(filedir, coords):
    """Writes coordinates into point cloud file in ASCII"""
    if os.path.exists(filedir): os.system('rm '+filedir)
    f = open(filedir,'a+')
    f.writelines(['ply\n','format ascii 1.0\n'])
    f.write('element vertex '+str(coords.shape[0])+'\n')
    f.writelines(['property float x\n','property float y\n','property float z\n'])
    f.write('end_header\n')
    coords = coords.astype('int')
    for p in coords:
        f.writelines([str(p[0]), ' ', str(p[1]), ' ',str(p[2]), '\n'])
    f.close() 

    return

def read_ply_ascii_geo(filedir):
    """Reads point cloud file in ASCII"""
    files = open(filedir)
    data = []
    for i, line in enumerate(files):
        wordslist = line.split(' ')
        try:
            line_values = []
            for i, v in enumerate(wordslist):
                if v == '\n': continue
                line_values.append(float(v))
        except ValueError: continue
        data.append(line_values)
    data = np.array(data)
    coords = data[:,0:3].astype('int')

    return coords

def point2sparse(block, device):
    """Create a sparse tensor with coordinates given by block and all features equal to 1."""
    features = np.ones((block.shape[0], 1), dtype=np.float32)
    batch_index = np.zeros((block.shape[0], 1), dtype=block.dtype)
    coordinates = np.concatenate((batch_index, block), axis=1).astype(np.int32)
    
    x = ME.SparseTensor(torch.from_numpy(features), torch.from_numpy(coordinates), device = device)

    return x

def istopk(data, nums, rho=1.0):
    """ Input data is sparse tensor and nums is a list of shape [batch_size].
    Returns a boolean vector of the same length as `data` that is True
    where an element of `data` is the top k (=nums*rho) value and False otherwise.
    """
    mask = torch.zeros(len(data), dtype=torch.bool)
    row_indices_per_batch = data._batchwise_row_indices
    for row_indices, N in zip(row_indices_per_batch, nums):
        k = int(min(len(row_indices), N*rho))
        _, indices = torch.topk(data.F[row_indices].squeeze().detach().cpu(), k)# must CPU.
        mask[row_indices[indices]]=True

    return mask.bool().to(data.device)

