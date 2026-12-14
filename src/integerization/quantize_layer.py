import torch
import torch.nn as nn

def quantize_layer(layer, weights_bd, bias_bd):
    
    search_optimal_precision = True if weights_bd <= 16 else False
    
    per_channel_shifts = _prepare_per_channel_shifts(layer.out_channels, layer._get_weights_of_ith_channel, layer.bias, layer.cum_bound, layer.in_bound, search_optimal_precision, weights_bd )
    
    layer.per_channel_shift = per_channel_shifts
    
    q_weight, q_bias = _quantize_layer_parameters(layer.kernel, layer.bias, weights_bd, bias_bd, layer.in_precision, layer._get_per_channel_shift_for_weights)
    
    q_weight, q_bias = _set_int_datatype(q_weight, weights_bd, q_bias, bias_bd)
    
    layer.is_quantized.fill_(True)
    
    layer_state_dict = layer.state_dict()
    layer_state_dict['kernel'] = q_weight
    layer_state_dict['bias']   = q_bias
    
    layer.load_state_dict(layer_state_dict, strict = False)
    
    layer.non_quant_layer_hook_handle.remove()

def _prepare_per_channel_shifts(num_out_cahnnels, _get_weights_of_ith_channel, bias, cum_bound, in_bound, search_optimal_precision, weights_bd):
    device = bias.device

    conv_ch_negative_sum     = torch.zeros(num_out_cahnnels, device=device)
    conv_ch_positive_sum     = torch.zeros(num_out_cahnnels, device=device)
    conv_ch_abs_positive_sum = torch.zeros(num_out_cahnnels, device=device)
    additional_precision     = torch.zeros(num_out_cahnnels, device=device)
    per_channel_shift        = torch.zeros(num_out_cahnnels, device=device, dtype=torch.int8)

    for i in range(num_out_cahnnels):
        conv_ch = _get_weights_of_ith_channel(i)
        conv_ch_negative = conv_ch[conv_ch < 0]
        conv_ch_positive = conv_ch[conv_ch > 0]
        conv_ch_negative_sum[i] = conv_ch_negative.sum()
        conv_ch_positive_sum[i] = conv_ch_positive.sum()
        conv_ch_abs_positive_sum[i] = conv_ch_positive.sum() - conv_ch_negative.sum()
        additional_precision[i] = conv_ch_abs_positive_sum[i].log2().ceil()
        per_channel_shift[i] = cum_bound - in_bound - additional_precision[i]
        per_channel_shift[i] = min(per_channel_shift[i], 15 - conv_ch.abs().max().log2().ceil())

    if bias is not None:
        bias_maximum_allowed_shift = ( cum_bound - torch.max(bias.squeeze(0).data.abs().log2().ceil(), torch.zeros(1, device=device)) ).to(dtype=torch.int8)
        per_channel_shift = torch.min(per_channel_shift, bias_maximum_allowed_shift)
        per_channel_shift -= 1

    if per_channel_shift.min() < 0:
        print('WARNING:Quantized_conv:negative_shift') #TODO: assert?
        
    if search_optimal_precision:
        per_channel_shift = _search_weights_precision( per_channel_shift, _get_weights_of_ith_channel, weights_bd )

    return per_channel_shift

def _search_weights_precision( max_allowed_shifts, _get_weights_of_ith_channel, weights_bd ):
    
    out_channels = max_allowed_shifts.numel()
    max_weights_value = 2 ** (weights_bd - 1) - 1
    min_weights_value = -max_weights_value - 1
    precision_opt = 0
    opt_per_channel_shifts = torch.zeros_like(max_allowed_shifts)
    
    for i in range(out_channels):
        best_loss = float('inf')
        float_weights  = _get_weights_of_ith_channel(i).clone()
        max_allowed_shift = max_allowed_shifts[i]
        
        for precision in range(0, max_allowed_shift + 1, 1):
            quantized_weights = float_weights * (2 ** precision)
            quantized_weights.round_()
            quantized_weights.clamp_(min_weights_value, max_weights_value)
            quantized_weights = quantized_weights / 2 ** precision
     
            loss = nn.functional.mse_loss(float_weights, quantized_weights)
            if loss < best_loss:
                best_loss = loss
                precision_opt = precision
        
        opt_per_channel_shifts[i] = precision_opt
        
    return opt_per_channel_shifts

def _quantize_layer_parameters(weight, bias, weights_bd, bias_bd, input_precision, _get_per_channel_shift_for_weights):
    quantized_weight = weight * (2 ** _get_per_channel_shift_for_weights().to(torch.int)) # torch.bitwise_left_shift
    quantized_weight.round_()

    weights_max_value = ( 1 << ( weights_bd - 1 ) ) - 1
    quantized_weight = torch.clamp( quantized_weight, -weights_max_value - 1, weights_max_value )

    if bias is not None:
        quantized_bias = bias * (2 ** (_get_per_channel_shift_for_weights().view(-1) + input_precision).to(torch.int)) # torch.bitwise_left_shift
        quantized_bias.round_()
        bias_max_value = (1 << ( bias_bd - 1 )) - 1
        quantized_bias = torch.clamp( quantized_bias, -bias_max_value, bias_max_value )
    else:
        quantized_bias = None

    return quantized_weight, quantized_bias

def _set_int_datatype(weight, weights_bd, bias, bias_bd):
    int_weight = weight.to(dtype=torch.int8 if weights_bd <= 8 else torch.int16)
    
    if bias is not None:
        int_bias = bias.to(dtype=torch.int8 if bias_bd <= 8 else torch.int32)
    else:
        int_bias = bias
        
    return int_weight, int_bias

def set_int_datatype(layer, weights_bd, bias_bd):
    layer.kernel.requires_grad = False
    layer.bias.requires_grad = False
    layer.kernel.data, layer.bias.data = _set_int_datatype(layer.kernel, weights_bd, layer.bias, bias_bd)
