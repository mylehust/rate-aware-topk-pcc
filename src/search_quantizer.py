import argparse
from copy import deepcopy
import os
import torch
import numpy as np
import json
import glob
import MinkowskiEngine as ME
from entropy_coding.entropy_models import GaussianConditional


from integerization.quantize_layer import quantize_layer, set_int_datatype as set_int_datatype_to_layer_parameters
import dl_coding_model
from loss_functions import bj_delta
import sparse_utils as sparse_utils


model_lambda = [0.05, 0.025, 0.01, 0.005, 0.0025]

z_offset = 31
z_range  = 63
quantized_module = 'hyper_synthesis_transform_scales'

in_bound_for_the_module = 7
output_precision_for_the_module = 7

def init_models(models_dir): 
    
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    models_list_all_qps = []
    models_for_1_qp = {}

    for lmbd in model_lambda:
        pth_read = os.path.join(models_dir, f'{lmbd}' + '.pth.tar')
 
        # hyper decoder
        hyper_decoder = dl_coding_model.HyperSynthesisTransformInt(32*4, latent_channels=args.latent_channels).to(device)
        ckpt = {k[len(quantized_module + "."):]: v for k, v in torch.load(pth_read)['state_dict'].items() if quantized_module in k}
        hyper_decoder.load_state_dict(ckpt)
        models_for_1_qp[quantized_module] = hyper_decoder.eval()
        # entropy 
        entropy = GaussianConditional(None).to(device)
        entropy.update_scale_table(dl_coding_model.get_scale_table(), force=False)
        models_for_1_qp['entropy'] = entropy.eval()
        
        models_list_all_qps.append(models_for_1_qp)
        models_for_1_qp = {}
   
    return models_list_all_qps

def encode(z_hat, res_y_hat, models):
        
    hyper_decoder = models[quantized_module]
    
    scales = hyper_decoder(z_hat, is_integer_pipeline=True)  
        
    # calculate estimated bits
    gaussian_conditional = models['entropy']
    transfer_scales_f = sparse_utils.transfer_features(res_y_hat.C, scales.C, scales.F)
    indexes = gaussian_conditional.build_indexes(transfer_scales_f)
    # Reshapes tensors that go to entropy bottleneck
    indexes = torch.permute(torch.unsqueeze(indexes, 0), (0, 2, 1))
    y_features_reshaped = torch.permute(torch.unsqueeze(res_y_hat.F, 0), (0, 2, 1))
    # Compress main bitstream
    string = gaussian_conditional.compress(y_features_reshaped, indexes, means=None)

    return len(string[0]) * 8

def read_metrics_for_calibration_dataset(dump_dir):
    dist = np.zeros([22, 5])
    anchor_float_bpp = np.zeros([22, 5])
    in_points = np.zeros([22, 5])

    for seq in np.arange(22):
        for qp, lmbd in enumerate(model_lambda):
            f = open(os.path.join(dump_dir, f'{lmbd}', 'metrics', f'{seq:05d}.pkl.json'))
            data_dump = json.load(f)  
            f.close()

            dist[seq, qp] = data_dump['d1psnr']
            anchor_float_bpp[seq, qp] = data_dump['bpp']
            in_points[seq, qp] = data_dump['in_points']

    return dist, anchor_float_bpp, in_points

def calculate_bd_rate(anchor_float_bpp, test_bpp, dist_metrics):
    
    bd_rate = np.zeros(len(dist_metrics))

    avg_bd_rate = 0
    for seq in np.arange(len(dist_metrics)):                    
        bd_rate[seq] = bj_delta(anchor_float_bpp[seq, :], dist_metrics[seq, :], test_bpp[seq, :], dist_metrics[seq, :], mode=1)
        avg_bd_rate += bd_rate[seq]
        
    avg_bd_rate /= len(bd_rate)

    return avg_bd_rate

def get_list_of_layers_for_quantization(models):
    
    quantized_layers = []
    
    modules_dict = dict( models[quantized_module].named_modules() )
    
    for name, layer in modules_dict.items():
        if isinstance(layer, ME.MinkowskiGenerativeConvolutionTranspose) or isinstance(layer, ME.MinkowskiConvolution):
            quantized_layers.append(name)
            
    return quantized_layers

def set_param(models_for_all_qps, quantized_module, layer_name, param_name, value):
    for model in models_for_all_qps:
        model[f"{quantized_module}"].__getattr__(layer_name).__setattr__(param_name, value)

def set_name_and_parent_name(models_for_all_qps, quantized_module, layer_name):
    for model in models_for_all_qps:
        parent_name = f"{quantized_module}"
        model[parent_name].__getattr__(layer_name).parent_name = parent_name
        model[parent_name].__getattr__(layer_name).name = layer_name
            
def register_forward_pre_hook(models_for_all_qps, quantized_module, layer_name, hook):
    for model in models_for_all_qps:
        layer = model[f"{quantized_module}"].__getattr__(layer_name)
        layer.non_quant_layer_hook_handle = layer.register_forward_pre_hook(hook)
            
def set_int_datatype(models_for_all_qps, quantized_module, layers_for_quant, weights_bd, bias_bd):
    for model in models_for_all_qps:
        for layer_name in layers_for_quant:
            layer = model[f"{quantized_module}"].__getattr__(layer_name)
            set_int_datatype_to_layer_parameters(layer, weights_bd, bias_bd)

def save_quantized_models(models_dir, quantized_models_dir, quantized_models, quantized_module):
    
    print(f"Saving quantized models to {quantized_models_dir}...")
        
    #For hyper_entropy just state_dict() -> load_state_dict() is enough for quantization
    from pathlib import Path
    
    for qp_idx, lmbd in enumerate(model_lambda):
        Path(quantized_models_dir).mkdir(parents=True, exist_ok=True)
        non_quantized_model_path = os.path.join(models_dir, f'{lmbd}' + '.pth.tar')
        quantized_model_path     = os.path.join(quantized_models_dir, f'{lmbd}' + '.pth.tar')
        checkpoint = torch.load(non_quantized_model_path)
        
        checkpoint['state_dict'].update({quantized_module + "." + k: v for k, v in quantized_models[qp_idx][quantized_module].state_dict().items()})
                
        # Update entropy bottleneck variables
        temp_model = dl_coding_model.CodingModel(32, 1, latent_channels=args.latent_channels, with_pruning=False)
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        temp_model.load_state_dict(checkpoint["state_dict"])
        temp_model.to(device)
        temp_model.update()
        checkpoint["state_dict"] = temp_model.state_dict()

        torch.save(checkpoint, quantized_model_path)

def choose_per_layer_precision(args):
    curr_models      = init_models(args.model_dir)
    dist, anchor_float_bpp, in_points = read_metrics_for_calibration_dataset(args.dumped_data_dir) # distortion doesn't change through test
    layers_for_quant = get_list_of_layers_for_quantization(curr_models[0])
    print(f'Float anchor bpp = {anchor_float_bpp}')     #TODO: Tim: logging
    print('Layers for quantization:', layers_for_quant)
    
    in_bound = args.activations_bd - 1
    max_signal_value = (2**in_bound) - 1
    
    for layer_num, layer_name in enumerate(layers_for_quant):
        set_name_and_parent_name(curr_models, quantized_module, layer_name)
        set_param(curr_models, quantized_module, layer_name, 'in_bound', in_bound)
        set_param(curr_models, quantized_module, layer_name, 'max_signal_value', max_signal_value)
        register_forward_pre_hook(curr_models, quantized_module, layer_name, non_quantized_layers_forward_pre_hook) #this hook uses 'max_signal_value' in non-quantized layers
        
    set_param(curr_models, quantized_module, layers_for_quant[0], 'in_bound', in_bound_for_the_module)
      
    for layer_num, layer_name in enumerate(layers_for_quant):
        best_bd_rate = float('inf')
        is_not_last_layer = layer_num < ( len(layers_for_quant) - 1 )
        
        quantize_layer_in_all_models(curr_models, quantized_module, layer_name, args.weights_bd, args.bias_bd) #in_bound is stable
        max_precision = calculate_max_precision(curr_models, layer_name)
        
        search_range = range(max_precision, args.precision_min - 1, -1) if is_not_last_layer else [output_precision_for_the_module]
        assert[output_precision_for_the_module < max_precision]
        
        best_precision = max_precision
        for precision in search_range:
            set_param(    curr_models, quantized_module, layers_for_quant[layer_num],     'out_precision', precision)
            if is_not_last_layer:
                set_param(curr_models, quantized_module, layers_for_quant[layer_num + 1], 'in_precision',  precision)
            
            test_bpp = get_average_bpp_for_calibration_set(curr_models, args.dumped_data_dir, in_points)
            bd_rate  = calculate_bd_rate(anchor_float_bpp, test_bpp, dist)
            
            print(f'layer: {layer_name}: precision = {precision} \t, best BD-rate: {best_bd_rate:.3f}, BD-rate {bd_rate:.3f}')
                
            if bd_rate < best_bd_rate:
                print(f'===>    better bpp is found ===>    bdrate {bd_rate}')
                best_bd_rate = bd_rate
                # best_models = deepcopy(curr_models)
                best_precision = precision
                
                
        set_param(    curr_models, quantized_module, layers_for_quant[layer_num],     'out_precision', best_precision)
        if is_not_last_layer:
            set_param(curr_models, quantized_module, layers_for_quant[layer_num + 1], 'in_precision',  best_precision)
    
    set_int_datatype(curr_models, quantized_module, layers_for_quant, args.weights_bd, args.bias_bd)
    save_quantized_models(args.model_dir, args.quantized_models_dir, curr_models, quantized_module)
    
def calculate_max_precision(models_for_all_qps, layer_name): #it is needed to avoid negative shifts
    layer = models_for_all_qps[0][f"{quantized_module}"].__getattr__(layer_name)
    max_precision = layer.per_channel_shift.min() + layer.in_precision
    return max_precision

def non_quantized_layers_forward_pre_hook(self, input):
    x = input[0]
    x_clip = (x.F).clamp_(-self.max_signal_value, self.max_signal_value)
    x_clip = x_clip.to(torch.float32) / (2 ** self.in_precision)
    x = ME.SparseTensor(x_clip, tensor_stride=x.tensor_stride, device = x.device, coordinate_map_key=x.coordinate_map_key, coordinate_manager=x.coordinate_manager)
    return x

def quantize_layer_in_all_models(models, quantized_module, layer_name, weights_bd, bias_bd):
    for model in models:
        layer = model[f"{quantized_module}"].__getattr__(layer_name)
        quantize_layer(layer, weights_bd, bias_bd)

def get_average_bpp_for_calibration_set(models_list, dumped_data_dir, in_points):
    
    total_bpp = np.zeros([22, 5])
    for qp, lmbd in enumerate(model_lambda):       
        model_data_dir = os.path.join(dumped_data_dir, f'{lmbd}')
        z_hat_dirs     = os.path.join(model_data_dir, 'z_hat/')
        res_y_hat_dirs = os.path.join(model_data_dir, 'y_res_hat/')
        
        num_qps = len(model_lambda)
        total_bits_per_qp = torch.zeros(num_qps)
        seqs = sorted(glob.glob(os.path.join(z_hat_dirs, "C_*")))
        
        for seq_idx, current_seq in enumerate(seqs):
            current_seq = os.path.basename(current_seq)
            z_hat_C = torch.load(os.path.join(z_hat_dirs, current_seq))
            res_y_hat_C = torch.load(os.path.join(res_y_hat_dirs, current_seq))
            z_hat_F = torch.load(os.path.join(z_hat_dirs, current_seq.replace('C_', 'F_')))
            res_y_hat_F = torch.load(os.path.join(res_y_hat_dirs, current_seq.replace('C_', 'F_')))

            z_hat_F = torch.clamp(torch.from_numpy(z_hat_F), -z_range, z_range - z_offset - 1)

            z_hat = ME.SparseTensor(z_hat_F, torch.from_numpy(z_hat_C), tensor_stride=32, device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'))
            res_y_hat = ME.SparseTensor(torch.from_numpy(res_y_hat_F), torch.from_numpy(res_y_hat_C), tensor_stride=32, device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'))

            bits = encode(z_hat, res_y_hat, models_list[qp])
                
            total_bpp[seq_idx, qp] = bits / in_points[seq_idx, qp]
                    
    return total_bpp

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent_channels", type=int, default=128, help="Number of channels of latent representation (default: %(default)s).")
    # paths
    parser.add_argument('--dumped_data_dir', type=str, default='', help='directory to read summary, zhat and yhat data')
    parser.add_argument('--model_dir',    type=str, default='./models/Codec', help='float models path')
    # log and debug
    parser.add_argument('--debug',        type=int, default=1, help='')
    parser.add_argument('--log_only_best',type=int, default=1, help='')
    parser.add_argument('--log_filename', type=str, default='per_layer_parameters.txt', help='')
    # search quantization params
    parser.add_argument('--weights_bd',    type=int, default=8,  help='weights bit depth')
    parser.add_argument('--activations_bd',type=int, default=16, help='max allowed input bd value is 15, for 16-bit')
    parser.add_argument('--bias_bd',       type=int, default=32, help='bit depth of biases')
    parser.add_argument('--precision_min', type=int, default=0,  help='smallest precision value to search')
    # results saving
    parser.add_argument('--quantized_models_dir',type=str, default='./models/Codec_quantized', help='result quantized models are saved')

    args, _ = parser.parse_known_args()

    choose_per_layer_precision(args)
        
    print("All set.")
