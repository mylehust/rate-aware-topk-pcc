import argparse
import sys
import os
import numpy as np
import glob
import pickle
import gzip
import time
import multiprocessing
import shutil

from absl import app
from absl.flags import argparse_flags

import pc2vox
import sampling
import geo_coding
import color_coding


def compress(args):
    """Compresses all test voxel_blocks."""
    begin_time = time.time()
    # Manage input and output directories
    in_file = os.path.abspath(args.input_file)
    if not in_file.endswith('.ply'):
        raise ValueError("Input must be a PLY file (.ply extension).")

    pc_filename = os.path.splitext(os.path.basename(in_file))[0]
    stream_dir = os.path.join(os.path.abspath(args.output_dir), pc_filename)
    os.makedirs(stream_dir, exist_ok=True)

    # Load input PC, get list of coordinates
    if args.topk_metric.lower() == 'd2':
        get_normals = True
    else:
        get_normals = False

    print("\n\nLoading " + in_file + "\n\n")
    in_points, in_colors, in_normals = pc2vox.load_pc(in_file, with_color=(args.mode != 'geo'), with_normals=get_normals)
    
    # Encode PC geometry
    if args.mode == 'color':
        print("\n\nLoading decoded geometry\n\n")
        if args.dec_geo_dir is None:
            in_file = os.path.join(stream_dir, pc_filename) + ".geo_enc.ply"
        else:
            in_file = args.dec_geo_dir

        if os.path.isfile(in_file):
            dec_geo, _, _ = pc2vox.load_pc(in_file)
        else:
            raise ValueError("Decoded geometry file not found. Please specify the location of the decoded geometry using '--dec_geo_dir'.")
    else:
        print("\n\nEncoding geometry\n\n")
        conn1, conn2 = multiprocessing.Pipe()
        multiprocessing.set_start_method('spawn')
        process = multiprocessing.Process(target=geo_coding.encoder, args=(args, in_points, in_normals, os.path.join(stream_dir, pc_filename), conn2))
        process.start()
        dec_geo = conn1.recv()
        if dec_geo is None:
            raise Exception("A fatal error occurred when encoding the geometry.")
            exit()
        process.join()

    # Get bitstream size
    geo_stream_size = os.path.getsize(os.path.join(stream_dir, pc_filename) + ".geo.gz")
    col_stream_0_size = 0
    col_stream_1_size = 0
    meta_stream_size = 0

    geo_time = time.time()

    if args.mode != 'geo':
        # Recolor the decoded PC geometry
        print("\n\nRecoloring\n\n")
        dec_geo_up = sampling.pc_upsampling(dec_geo, args.scale)
        rec_col = color_coding.interpolation(in_points, in_colors, dec_geo_up)
        pc2vox.save_pc(os.path.join(stream_dir, pc_filename) + ".col_enc.ply", dec_geo, rec_col)

        # Compute bounding box of decoded geometry
        bbox = int(2**np.ceil(np.log2(np.max(np.max(dec_geo, 0) - np.min(dec_geo, 0)))))

        # Run V-PCC projection
        print("\n\n3D to 2D projection\n\n")
        color_coding.projection(stream_dir, os.path.join(stream_dir, pc_filename) + ".col_enc.ply", bbox)

        # Run JPEG AI VM image coding
        print("\n\nEncoding 2D image (JPEG AI)\n\n")
        color_coding.image_encoding(args.jpegai_env, stream_dir, args.color_rate_idx, args.cuda)

        # Get bitstream size        
        for file_0 in glob.glob(os.path.join(stream_dir, "jpegai/bit/VM_[0-9][0-9]-[0-9][0-9]_00000_TE*.bits")):
            col_stream_0_size += os.path.getsize(file_0)
        for file_1 in glob.glob(os.path.join(stream_dir, "jpegai/bit/VM_[0-9][0-9]-[0-9][0-9]_10000_TE*.bits")):
            col_stream_1_size += os.path.getsize(file_1)
        meta_stream_size = os.path.getsize(os.path.join(stream_dir, "metadata.txt"))
    
    # Print bitstream size
    f = open(os.path.join(stream_dir, "bitstream_stats.log"), "w")
    f.writelines(["\nBitstream stats:",
                    "\n\n\tGeometry: " + str(geo_stream_size) + " B",
                    "\n\tColor: " + str(col_stream_0_size + col_stream_1_size) + " B",
                    "\n\tMetadata: " + str(meta_stream_size) + " B",
                    "\n\n\tTotal: " + str(geo_stream_size + col_stream_0_size + col_stream_1_size + meta_stream_size) + " B"])
    f.close()

    # Print encoding time
    end_time = time.time()
    f = open(os.path.join(stream_dir, "time_stats.log"), "w")
    f.writelines(["\nCoding time stats:",
                    "\n\n\tEncoding: ",
                    "\n\t\tGeometry: " + str(geo_time - begin_time) + " seconds"
                    "\n\t\tTotal: " + str(end_time - begin_time) + " seconds"])
    f.close()

    if not args.keep_intermediate_files:
        for tmpfile in glob.glob(os.path.join(stream_dir, "*.ply")):
            os.remove(tmpfile)
        if args.mode != 'geo':
            shutil.rmtree(os.path.join(stream_dir, "color_crops"), ignore_errors=True)
            shutil.rmtree(os.path.join(stream_dir, "v-pcc_dump"), ignore_errors=True)
            for tmpfile in glob.glob(os.path.join(stream_dir, "*.png")):
                os.remove(tmpfile)
            for tmpfile in glob.glob(os.path.join(stream_dir, "*.rgb")):
                os.remove(tmpfile)

    print("\n\nEncoding finished with success!\n\n")


def decompress(args):
    """Decompresses all test voxel_blocks."""
    begin_time = time.time()
    # Manage input and output directories
    stream_filename = os.path.abspath(args.input_file)    
    if not stream_filename.endswith('.gz'):
        raise ValueError("Input bitstream file must have .gz extension.")

    if args.mode == 'color':
        print("\n\nLoading decoded geometry\n\n")
        if args.dec_geo_dir is None:
            in_file = stream_filename + ".geo_dec.ply"
            in_file2 = stream_filename + ".geo_dec_lowres.ply"
        else:
            in_file = args.dec_geo_dir
            in_file2 = args.dec_geo_dir.replace('.ply', '_lowres.ply')

        if os.path.isfile(in_file):
            dec_geo, _, _ = pc2vox.load_pc(in_file)
        else:
            raise ValueError("Decoded geometry file (" + in_file + ") not found. Please specify the location of the decoded geometry using '--dec_geo_dir'.")
        
        if os.path.isfile(in_file2):
            dec_geo_low_res, _, _ = pc2vox.load_pc(in_file2)
        else:
            raise ValueError("Decoded geometry file (" + in_file2 + ") not found.")
        
        with gzip.open(stream_filename, 'rb') as f:
            _, _, _, sfactor, _, _, _, color_rate_idx, _, _ = pickle.load(f)
    else:
        print("\n\nDecoding geometry\n\n")
        dec_geo, dec_geo_low_res, sfactor, color_rate_idx = geo_coding.decoder(args, stream_filename)

    geo_time = time.time()

    if args.mode != 'geo':
        # Run JPEG AI VM image decoding
        print("\n\nDecoding 2D image (JPEG AI)\n\n")
        color_coding.image_decoding(args.jpegai_env, os.path.dirname(stream_filename), color_rate_idx, args.cuda)

        # Compute bounding box of decoded geometry
        bbox = int(2**np.ceil(np.log2(np.max(np.max(dec_geo_low_res, 0) - np.min(dec_geo_low_res, 0)))))

        # Run inverse V-PCC projection
        print("\n\n2D to 3D inverse projection\n\n")
        color_coding.inverse_projection(os.path.dirname(stream_filename), stream_filename, bbox)

        # Color Super-Resolution with Interpolation
        print("\n\nColor super-resolution\n\n")
        dec_points, dec_colors, _ = pc2vox.load_pc(stream_filename + ".geo_dec_col_dec_lowres.ply", with_color=(args.mode != 'geo'))
        sr_col = color_coding.interpolation(sampling.pc_upsampling(dec_points, sfactor), dec_colors, dec_geo)
        pc2vox.save_pc(stream_filename + ".dec_final.ply", dec_geo, sr_col)

    # Print decoding time
    end_time = time.time()
    f = open(os.path.join(os.path.dirname(stream_filename), "time_stats.log"), "a")
    f.writelines(["\n\n\tDecoding: ",
                  "\n\t\tGeometry: " + str(geo_time - begin_time) + " seconds"
                  "\n\t\tTotal: " + str(end_time - begin_time) + " seconds"])
    f.close()

    if not args.keep_intermediate_files:
        if args.mode != 'geo':
            for tmpfile in glob.glob(os.path.join(os.path.dirname(stream_filename), "*geo.gz.geo_dec*.ply")):
                os.remove(tmpfile)
            for tmpfile in glob.glob(os.path.join(os.path.dirname(stream_filename), "*.png")):
                os.remove(tmpfile)
            for tmpfile in glob.glob(os.path.join(os.path.dirname(stream_filename), "*.rgb")):
                os.remove(tmpfile)
            shutil.rmtree(os.path.join(os.path.dirname(stream_filename), "color_crops"), ignore_errors=True)
            shutil.rmtree(os.path.join(os.path.dirname(stream_filename), "v-pcc_dump"), ignore_errors=True)
            shutil.rmtree(os.path.join(os.path.dirname(stream_filename), "jpegai/rec_dec"), ignore_errors=True)
            shutil.rmtree(os.path.join(os.path.dirname(stream_filename), "jpegai/rec"), ignore_errors=True)
        else:
            for tmpfile in glob.glob(os.path.join(os.path.dirname(stream_filename), "*res.ply")):
                os.remove(tmpfile)
        for tmpfile in glob.glob(os.path.join(os.path.dirname(stream_filename), "*enc.ply")):
            os.remove(tmpfile)

    print("\n\nDecoding finished with success!\n\n")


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
    parser.add_argument(
        "--non_quantized", action="store_true",
        help="Do not use quantized hyper synthesis model.")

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
        "-r", dest="rate_idx", type=int, choices=range(0, 5), required=True,
        help="Rate index for geometry coding: 0 - Lowest rate; 4 - Highest rate.")
    compress_cmd.add_argument(
        "-o", dest="output_dir", type=str, required=True,
        help="Directory where the compressed Point Cloud will be saved.")
    # GEOMETRY CODING
    # General coding parameters
    compress_cmd.add_argument(
        "--model_dir", type=str, default="../models/Codec_quantized/",
        help="Path to the DL coding model checkpoint.")
    compress_cmd.add_argument(
        "--blk_size", type=int, default=128,
        help="Size of the 3D coding block units.")
    compress_cmd.add_argument(
        "--q_step", type=float, default=1,
        help="Explicit quantization step.")
    compress_cmd.add_argument(
        "--scale", type=int, default=1,
        help="Down-sampling scale.")
    compress_cmd.add_argument(
        "--lossless_geo", action="store_true",
        help="Use residual encoding method to compress geometry losslessly.")
    compress_cmd.add_argument(
        "--with_pruning", action="store_true",
        help="Use voxel pruning in the decoder for lower complexity.")
    compress_cmd.add_argument(
        "--keep_intermediate_files", action="store_true",
        help="Keep intermediate PLY and PNG files for debugging.")
    # Top-k optimization parameters
    compress_cmd.add_argument(
        "--topk_metric", type=str, choices=['d1', 'd2'], default='d1',
        help="Metric to use for the optimized Top-k binarization."
             " Available: 'd1', 'd2'.")
    compress_cmd.add_argument(
        "--use_legacy_topk", action="store_true",
        help="Use legacy method for top-k optimization algorithm with full search.")
    compress_cmd.add_argument(
        "--use_adaptive_topk", action="store_true",
        help="Use adaptive fast Top-k optimization.")
    compress_cmd.add_argument(
        "--use_policy_topk", action="store_true",
        help="Use a trained policy model to select Top-k search parameters.")
    compress_cmd.add_argument(
        "--topk_policy_model", type=str, default="",
        help="Path to a trained Top-k policy model (.joblib).")
    compress_cmd.add_argument(
        "--topk_policy_safe_psnr_thresh", type=float, default=0.05,
        help="PSNR threshold used when the policy model predicts the safe class.")
    compress_cmd.add_argument(
        "--topk_policy_safe_factor", type=float, default=2.5,
        help="Multiplying/dividing factor used when the policy model predicts the safe class.")
    compress_cmd.add_argument(
        "--topk_policy_fast_psnr_thresh", type=float, default=0.10,
        help="PSNR threshold used when the policy model predicts the fastish class.")
    compress_cmd.add_argument(
        "--topk_policy_fast_factor", type=float, default=3.0,
        help="Multiplying/dividing factor used when the policy model predicts the fastish class.")
    compress_cmd.add_argument(
        "--max_topk", type=int, default=10,
        help= "Define the maximum factor used by the Top-K optimization algorithms.")
    compress_cmd.add_argument(
        "--topk_patience", type=int, default=5,
        help= "Define the patience for early stopping in the Top-K optimization algorithms.")
    compress_cmd.add_argument(
        "--topk_psnr_thresh", type=float, default=0.025,
        help="PSNR difference threshold used by the fast Top-k search.")
    compress_cmd.add_argument(
        "--topk_multiplying_factor", type=float, default=2,
        help="Multiplying/dividing factor used by the fast Top-k search.")
    compress_cmd.add_argument(
        "--topk_initial_rho", type=float, default=1,
        help="Initial rho used by the fast Top-k search.")
    # Super-Resolution parameters 
    compress_cmd.add_argument(
        "--use_super_res", action="store_true",
        help= "Use Basic Upsampling (False) or Super-Resolution - SR (True).")
    compress_cmd.add_argument(
        "--sr_model_dir", type=str, default="../models/SR/",
        help="Path to the DL SR model checkpoint.")
    # COLOR CODING
    compress_cmd.add_argument(
        "--jpegai_env", type=str, default="jpeg_ai_vm",
        help="Name of the JPEG AI VM conda environment.")
    compress_cmd.add_argument(
        "--color_rate_idx", type=int, choices=range(0, 5), default=4,
        help= "JPEG AI VM rate index for color coding: 0 - 0.12 bpp; 1 - 0.25 bpp; 2 - 0.50 bpp; 3 - 0.75 bpp; 4 - 1.00 bpp.")
    compress_cmd.add_argument(
        "--dec_geo_dir", type=str, default=None,
        help="Path to the already decoded geometry (PLY file), in case of color coding only.")


    # 'decompress' subcommand
    decompress_cmd = subparsers.add_parser(
        "decompress",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Reads a bitstream file, decodes the voxel blocks, and reconstructs the Point Cloud.")
    decompress_cmd.add_argument(
        "-i", dest="input_file", type=str, required=True,
        help="Input bitstream filename (.gz).")
    decompress_cmd.add_argument(
        "--model_dir", type=str, default="../models/Codec_quantized/",
        help="Path to the DL coding model checkpoint.")
    decompress_cmd.add_argument(
        "--keep_intermediate_files", action="store_true",
        help="Keep intermediate PLY and PNG files for debugging.")
    decompress_cmd.add_argument(
        "--sr_model_dir", type=str, default="../models/SR/",
        help="Path to the DL SR model checkpoint.")
    # COLOR CODING
    decompress_cmd.add_argument(
        "--jpegai_env", type=str, default="jpeg_ai_vm",
        help="Name of the JPEG AI VM conda environment.")
    decompress_cmd.add_argument(
        "--dec_geo_dir", type=str, default=None,
        help="Path to the already decoded geometry (PLY file), in case of color decoding only.")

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
    elif args.command == "decompress":
        decompress(args)


if __name__ == "__main__":
    app.run(main, flags_parser=parse_args)
