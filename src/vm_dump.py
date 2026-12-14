import argparse
import sys
import os
import json
import gzip
import pickle
from torch.utils.data import DataLoader

import torch
import MinkowskiEngine as ME

from absl import app
from absl.flags import argparse_flags

import dl_coding_model
import topk
import sparse_utils
import loss_functions
from pcdata import PCdataFolder


lmbdas = ["0.05", "0.025", "0.01", "0.005", "0.0025"]


def compress(args):
    """Compresses all calibration data and dumps the latents."""
    # Manage input and output directories

    device = torch.device("cpu")

    cal_dataset = PCdataFolder(args.input_file)

    cal_dataloader = DataLoader(
        cal_dataset,
        batch_size=1,
        num_workers=12,
        shuffle=False,
        pin_memory=(device == "cpu"),
        collate_fn=sparse_utils.collate_pc_name_fn
    )

    for lmb in lmbdas:

        out_path = os.path.join(os.path.abspath(args.output_dir), lmb)
        os.makedirs(os.path.join(out_path, 'y_hat'), exist_ok=True)
        os.makedirs(os.path.join(out_path, 'y_res_hat'), exist_ok=True)
        os.makedirs(os.path.join(out_path, 'z_hat'), exist_ok=True)
        os.makedirs(os.path.join(out_path, 'metrics'), exist_ok=True)
        os.makedirs(os.path.join(out_path, 'bitstreams'), exist_ok=True)
        os.makedirs(os.path.join(out_path, 'rec'), exist_ok=True)

        # Load the latest model checkpoint
        model = dl_coding_model.CodingModel(args.num_filters, 1, latent_channels=args.latent_channels, with_pruning=args.with_pruning)

        ckpt = torch.load(os.path.join(args.model_dir, lmb + '.pth.tar'), map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        model.update()

        # Process each PC from the calibration dataset
        with torch.no_grad():
            for (coords, feats, filename) in cal_dataloader:
                filename = os.path.basename(filename[0])
                x = ME.SparseTensor(feats, coords, device = device)
                in_points = coords.shape[0]
                # Encode block
                with torch.no_grad():
                    tensors = model.compress(x, torch.tensor(args.q_step).to(torch.device(device)))
                # Decode block
                if args.with_pruning:
                    with torch.no_grad():
                        out_tensors = model.decompress(tensors["strings"], torch.tensor(args.q_step).to(torch.device(device)), tensors["coordinates"], tensors["num_points_list"])
                else:
                    with torch.no_grad():
                        out_tensors = model.decompress(tensors["strings"], torch.tensor(args.q_step).to(torch.device(device)), tensors["coordinates"])

                # Dump latents to file
                z_hat = out_tensors["z_hat"]
                y_hat = out_tensors["y_hat"]
                y_res_hat = out_tensors["y_res_hat"]

                if isinstance(y_hat.C, torch.Tensor):
                    torch.save(y_hat.C.numpy(), os.path.join(out_path, 'y_hat', 'C_{name}'.format(name=filename)))
                else:
                    raise ValueError("Type of decision isn't torch tensor")
                if isinstance(y_hat.F, torch.Tensor):
                    torch.save(y_hat.F.numpy(), os.path.join(out_path, 'y_hat', 'F_{name}'.format(name=filename)))
                else:
                    raise ValueError("Type of decision isn't torch tensor")
                
                if isinstance(y_res_hat.C, torch.Tensor):
                    torch.save(y_res_hat.C.numpy(), os.path.join(out_path, 'y_res_hat', 'C_{name}'.format(name=filename)))
                else:
                    raise ValueError("Type of decision isn't torch tensor")
                if isinstance(y_res_hat.F, torch.Tensor):
                    torch.save(y_res_hat.F.numpy(), os.path.join(out_path, 'y_res_hat', 'F_{name}'.format(name=filename)))
                else:
                    raise ValueError("Type of decision isn't torch tensor")

                if isinstance(z_hat.C, torch.Tensor):
                    torch.save(z_hat.C.numpy(), os.path.join(out_path, 'z_hat', 'C_{name}'.format(name=filename)))
                else:
                    raise ValueError("Type of decision isn't torch tensor")
                if isinstance(z_hat.F, torch.Tensor):
                    torch.save(z_hat.F.numpy(), os.path.join(out_path, 'z_hat', 'F_{name}'.format(name=filename)))
                else:
                    raise ValueError("Type of decision isn't torch tensor")
                
                # Compute rate
                bitstream = tensors["strings"]

                # with gzip.open(os.path.join(out_path, 'bitstreams', '{name}.gz'.format(name=filename)), "wb") as f:
                #     pickle.dump(bitstream, f, pickle.HIGHEST_PROTOCOL)
        
                # bpp = os.path.getsize(os.path.join(out_path, 'bitstreams', '{name}.gz'.format(name=filename))) * 8 / in_points

                bpp = len(bitstream[0][0]) * 8 / in_points

                # Compute quality
                x_hat = out_tensors["x_hat"]
                _, sorted_probabilities_index = torch.sort(x_hat.F[:,0], descending=True)
                sorted_x_hat_geo = x_hat.C[sorted_probabilities_index].cpu().numpy()
                final_rho = topk.fast_topk_optimization(coords, None, sorted_x_hat_geo,                                                        
                                                        in_points, args.topk_metric, args.blk_size)
                    
                decoded_x = sorted_x_hat_geo[:round(in_points*final_rho)]

                psnr = loss_functions.psnr(loss_functions.point2point(coords, decoded_x)[0], args.blk_size - 1)

                with open(os.path.join(out_path, 'metrics', '{name}.json'.format(name=filename)), "w") as outfile:
                    json.dump({"bpp": bpp, "d1psnr": psnr, "in_points": in_points}, outfile)

                # Dump decoded PC
                sparse_utils.write_ply_ascii_geo(os.path.join(out_path, 'rec', '{name}_ori.ply'.format(name=filename)), coords[:, 1:].numpy())
                sparse_utils.write_ply_ascii_geo(os.path.join(out_path, 'rec', '{name}_dec.ply'.format(name=filename)), decoded_x[:, 1:])



def parse_args(argv):
    """Parses command line arguments."""
    parser = argparse_flags.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # High-level options.
    parser.add_argument(
        "--mode", choices=['geo', 'color', 'geo_color'], default='geo_color',
        help="Compress only geometry, color, or both.")
    parser.add_argument(
        "--num_filters", type=int, default=32,
        help="Number of filters in first convolutional layer (default: %(default)s).")
    parser.add_argument(
        "--latent_channels", type=int, default=128,
        help="Number of channels of latent representation (default: %(default)s).")
    parser.add_argument(
        "--sr_filters", type=int, default=16,
        help="Number of filters in first convolutional layer of SR model (default: %(default)s).")
    parser.add_argument(
        "--cuda", action="store_true",
        help="Use cuda")

    subparsers = parser.add_subparsers(
        title="commands", dest="command",
        help="What to do: "
             "'compress' reads the test PC file and writes a compressed binary stream."
             "'decompress' reads the binary stream and reconstructs the PC."
             "input filenames need to be provided. Invoke '<command> -h' for more information.")

    # 'compress' subcommand
    compress_cmd = subparsers.add_parser(
        "compress",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Reads a Point Cloud PLY file, compresses it, and writes the bitstream file.")
    # Mandatory arguments
    compress_cmd.add_argument(
        "-i", dest="input_file", type=str, required=True,
        help="Input Point Cloud filename (.ply).")
    compress_cmd.add_argument(
        "-o", dest="output_dir", type=str, required=True,
        help="Directory where the compressed Point Cloud will be saved.")
    # GEOMETRY CODING
    # General coding parameters
    compress_cmd.add_argument(
        "--model_dir", type=str, default="../models/Codec/",
        help="Path to the DL coding model checkpoint: ../models/Codec/")
    compress_cmd.add_argument(
        "--blk_size", type=int, default=128,
        help="Size of the 3D coding block units.")
    compress_cmd.add_argument(
        "--q_step", type=float, default=1,
        help="Explicit quantization step.")
    compress_cmd.add_argument(
        "--scale", type=int, default=1,
        help="Down-sampling scale. If 'None', it is automatically determined.")
    compress_cmd.add_argument(
        "--lossless_geo", action="store_true",
        help="Use residual encoding method to compress geometry losslessly.")
    compress_cmd.add_argument(
        "--with_pruning", action="store_true",
        help="Use voxel pruning in the decoder for lower complexity.")
    # Top-k optimization parameters
    compress_cmd.add_argument(
        "--topk_metric", type=str, choices=['d1', 'd2'], default='d1',
        help="Metric to use for the optimized Top-k binarization."
             " Available: 'd1', 'd2'.")
    compress_cmd.add_argument(
        "--use_legacy_topk", action="store_true",
        help="Use legacy method for top-k optimization algorithm with full search.")
    compress_cmd.add_argument(
        "--max_topk", type=int, default=10,
        help= "Define the maximum factor used by the Top-K optimization algorithms.")
    compress_cmd.add_argument(
        "--topk_patience", type=int, default=5,
        help= "Define the patience for early stopping in the Top-K optimization algorithms.")
    # Super-Resolution parameters 
    compress_cmd.add_argument(
        "--use_super_res", action="store_true",
        help= "Use Basic Upsampling (False) or Super-Resolution - SR (True).")
    compress_cmd.add_argument(
        "--sr_model_dir", type=str, default="../models/SR/",
        help="Path to the DL SR model checkpoint: ../models/SR/")
    # COLOR CODING
    compress_cmd.add_argument(
        "--jpegai_env", type=str, default="jpeg_ai_vm",
        help="Name of the JPEG AI VM conda environment.")
    compress_cmd.add_argument(
        "--color_rate_idx", type=int, choices=range(0, 5), default=4,
        help= "JPEG AI VM rate index for color coding: 0 - 0.06 bpp; 1 - 0.12 bpp; 2 - 0.25 bpp; 3 - 0.50 bpp; 4 - 0.75 bpp.")
    compress_cmd.add_argument(
        "--dec_geo_dir", type=str, default=None,
        help="Path to the already decoded geometry (PLY file).")


    # 'decompress' subcommand
    decompress_cmd = subparsers.add_parser(
        "decompress",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Reads a bitstream file, decodes the voxel blocks, and reconstructs the Point Cloud.")
    decompress_cmd.add_argument(
        "-i", dest="input_file", type=str, required=True,
        help="Input bitstream filename (.gz).")
    decompress_cmd.add_argument(
        "--model_dir", type=str, default="../models/Codec/",
        help="Path to the DL coding model checkpoint: ../models/Codec/")
    decompress_cmd.add_argument(
        "--sr_model_dir", type=str, default="../models/SR/",
        help="Path to the DL SR model checkpoint: ../models/SR/")
    # COLOR CODING
    decompress_cmd.add_argument(
        "--jpegai_env", type=str, default="jpeg_ai_vm",
        help="Name of the JPEG AI VM conda environment.")
    decompress_cmd.add_argument(
        "--dec_geo_dir", type=str, default=None,
        help="Path to the already decoded geometry (PLY file).")

    # Parse arguments
    args = parser.parse_args(argv[1:])
    if args.command is None:
        parser.print_usage()
        sys.exit(2)
    return args


def main(args):
    # Invoke subcommand
    if args.command == "compress":
        if args.use_super_res and not (args.scale == 2 or args.scale == 4):
            raise ValueError("Super Resolution is only available for scale factors 2 and 4") 
        if args.with_pruning and args.lossless_geo:
            raise ValueError("Lossless residual encoding not yet supported with pruning layers in the decoder")
        compress(args)


if __name__ == "__main__":
    app.run(main, flags_parser=parse_args)
