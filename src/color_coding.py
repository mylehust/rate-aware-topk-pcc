import numpy as np
import os
import subprocess
import glob
import shlex
import shutil

from sklearn.neighbors import NearestNeighbors
from scipy.interpolate import RBFInterpolator
from PIL import Image

MAX_IMAGE_SIZE_JAI = 8192


def interpolation(src_geo, src_col, trgt_geo):
    """Performs recoloring using an interpolation."""
    nbrs_src = NearestNeighbors(n_neighbors=20, algorithm='kd_tree').fit(src_geo)
    distance_src_trgt, idx_src_trgt = nbrs_src.kneighbors(trgt_geo, return_distance=True)
    
    trgt_col = np.zeros((trgt_geo.shape[0], 3))
    # For collocated points, simply copy the color; paint other points with nearest neighbors average color
    mask = distance_src_trgt == distance_src_trgt.min(axis=1, keepdims=True)
    temp = np.expand_dims(mask, axis=-1).astype(np.int32) * src_col[idx_src_trgt, :]
    trgt_col = np.divide(np.sum(temp, axis=1), np.sum(mask, axis=1, keepdims=True))

    # For points without direct correspondence, perform interpolation
    mask = np.flatnonzero(distance_src_trgt[:, 0] != 0)
    for i in mask:
        points = np.array(src_geo[idx_src_trgt[i, :], :])
        values = np.array(src_col[idx_src_trgt[i, :], :])
        coor_range = (np.max(points, axis=0) - np.min(points, axis=0)).astype(bool)

        try:
            rbf = RBFInterpolator(points[:, coor_range], values, kernel='linear', smoothing=0.01)
        except:
            pass
        else:
            temp = rbf(np.expand_dims(trgt_geo[i, coor_range], axis=0))
            if not np.isnan(temp).any():
                trgt_col[i, :] = temp

    trgt_col = np.floor(np.clip(trgt_col, 0, 255) + 0.5).astype(np.uint8)

    return trgt_col


def projection(in_dir, in_filename, bbox):
    """3D to 2D projection using V-PCCv20."""
    vpcc_dir = os.path.join(os.path.dirname(__file__), '../3rd_party/v-pcc')

    if bbox > 4096:
        bit_depth = 13
    elif bbox > 2048:
        bit_depth = 12
    elif bbox > 1024:
        bit_depth = 11
    else:
        bit_depth = 10

    # Define V-PCC arguments
    encoder_args = (" --configurationFolder=" + vpcc_dir + "/cfg/"
                    " --colorTransform=0"
                    " --profileCodecGroupIdc=3"
                    " --nbThread=8"
                    " --config=" + vpcc_dir + "/cfg/ctc-common.cfg"
                    " --config=" + vpcc_dir + "/cfg/vtm-all-intra.cfg"
                    " --config=" + vpcc_dir + "/cfg/base_" + str(bit_depth) + "_pc.cfg"
                    " --config=" + vpcc_dir + "/cfg/ctc-r5.cfg"
                    " --attributeVideo444=1"
                    " --attributeBGFill=1"
                    " --uncompressedDataPath=" + in_filename + ""
                    " --compressedStreamPath=" + in_dir + "/v-pcc_dump/test.bin"
                    " --reconstructedDataPath=" + in_dir + "/v-pcc_dump/test.rec.vvc.ply"
                    " --minimumImageWidth=" + str(bbox+64) + ""
                    " --minimumImageHeight=" + str(bbox/2) + ""
                    " --colormapPath=" + in_dir + "/00000_TE.rgb"
                    " --reconstructPC=0")

    if not os.path.exists(os.path.join(in_dir, "v-pcc_dump")):
        os.makedirs(os.path.join(in_dir, "v-pcc_dump"))

    # Run V-PCC
    subprocess.run(shlex.split(vpcc_dir + "/PccAppEncoder" + encoder_args), shell=False, check=True)

    # Convert RGBp image to PNG (with ImageMagick)
    basename = None
    for rgb_file in glob.glob(in_dir + "/00000_TE*.rgb"):
        basename = rgb_file.split("/0")[-1].split(".rgb")[0]
        resolution = rgb_file.split("00000_TE_")[-1].split("_8bit")[0]
        
        subprocess.run(shlex.split("convert -interlace plane -depth 8 -size " + resolution + " RGB:" + rgb_file + " " + in_dir + "/%d" + basename + ".png"), shell=False, check=True)
        
        break

    # Compute residue between near and far layers
    tmp = Image.open(in_dir + "/0" + basename + ".png")
    im0 = np.array(tmp)
    tmp = Image.open(in_dir + "/1" + basename + ".png")
    im1 = np.array(tmp)

    # Crop images to max size 8192
    crops_dir = os.path.join(in_dir, "color_crops")
    os.makedirs(crops_dir, exist_ok=True)
    metadata_filepath = in_dir + "/metadata.txt"
    with open(metadata_filepath, 'w') as f:
        f.write('')
    
    for i in range(im0.shape[0]//MAX_IMAGE_SIZE_JAI + 1) :
        for j in range(im0.shape[1]//MAX_IMAGE_SIZE_JAI + 1):

            cropped_im0 = im0[MAX_IMAGE_SIZE_JAI * i : MAX_IMAGE_SIZE_JAI * (i + 1), MAX_IMAGE_SIZE_JAI * j : MAX_IMAGE_SIZE_JAI * (j + 1)]
            cropped_im1 = im1[MAX_IMAGE_SIZE_JAI * i : MAX_IMAGE_SIZE_JAI * (i + 1), MAX_IMAGE_SIZE_JAI * j : MAX_IMAGE_SIZE_JAI * (j + 1)]
            
            residue_img = (cropped_im1.astype(int) - cropped_im0.astype(int))
            mask_r = np.abs(residue_img[:, :, 0]) < 1
            mask_g = np.abs(residue_img[:, :, 1]) < 1
            mask_b = np.abs(residue_img[:, :, 2]) < 1
            mask = mask_r | mask_g | mask_b
            residue_img[mask, :] = [0, 0, 0]
            residue_img = ((residue_img + 256) / 2).astype(np.uint8)

            # Trim residue image
            if len(np.where(mask == False)[0]) > 0:
                top_left = np.min(np.where(mask == False), axis=1)
                bottom_right = np.max(np.where(mask == False), axis=1)
                residue_img = residue_img[top_left[0]:bottom_right[0] + 1, top_left[1]:bottom_right[1] + 1, :]
                
                with open(metadata_filepath, 'r') as f:
                    prior_content = f.read()

                if len(prior_content) > 0:
                    prior_content += '\n'

                with open(metadata_filepath, 'w') as f:
                    f.write(prior_content + f'{i:02d}-{j:02d} {top_left[0]:02d} {top_left[1]:02d}')

                residue_cropped_im1 = Image.fromarray(residue_img)
                residue_cropped_im1.save(crops_dir + f"/{i:02d}-{j:02d}_1" + basename + ".png")

            cropped_im0 = Image.fromarray(cropped_im0)
            cropped_im0.save(crops_dir + f"/{i:02d}-{j:02d}_0" + basename + ".png")


def inverse_projection(in_dir, in_filename, bbox):
    """2D to 3D inverse projection using V-PCCv20."""
    # Generate far layer image from residue

    if bbox > 4096:
        bit_depth = 13
    elif bbox > 2048:
        bit_depth = 12
    elif bbox > 1024:
        bit_depth = 11
    else:
        bit_depth = 10

    # Read top left index of each cropped im1 from metadata
    with open(in_dir + "/metadata.txt", 'r') as f:
        metadata_lines = sorted(f.read().split('\n'))
    
    top_left = {x.split()[0]: x.split()[1:] for x in metadata_lines}

    png_files_0_glob = in_dir + "/jpegai/rec_dec/VM_[0-9][0-9]-[0-9][0-9]_00000_TE*.png"
    images = [None, None, None]

    for png_file_0 in sorted(glob.glob(png_files_0_glob)):
        
        crop_position = png_file_0.replace(in_dir + "/jpegai/rec_dec/VM_", "")[:5]
        basename_0 = png_file_0.split("/VM_" +  crop_position + "_0")[-1].split(".png")[0]

        cropped_im0 = np.array(Image.open(png_file_0))
        cropped_im1 = 128 * np.ones_like(cropped_im0, dtype=np.uint8)
        im1_paths = glob.glob(in_dir + "/jpegai/rec_dec/VM_" + crop_position + "_10000_TE*.png")

        if len(im1_paths):
            png_file_1 = im1_paths[0]
            cropped_im1_from_file = np.array(Image.open(png_file_1))
            
            cropped_im1[int(top_left[crop_position][0]):cropped_im1_from_file.shape[0] + int(top_left[crop_position][0]), 
                int(top_left[crop_position][1]):cropped_im1_from_file.shape[1] + int(top_left[crop_position][1]), 
                :] = cropped_im1_from_file.astype(int)

        cropped_residue_img = (cropped_im1.astype(int) * 2) - 256
        cropped_im2 = np.clip((cropped_residue_img + cropped_im0.astype(int)), 0, 255).astype(np.uint8)

        crop_position_x = int(crop_position.split('-')[0])
        crop_position_y = int(crop_position.split('-')[1])

        # Add crops to merged images
        for i, crop in enumerate([cropped_im0, cropped_im1, cropped_im2]):

            image = images[i]

            if crop_position_x == 0:
                if crop_position_y == 0:
                    image = crop
                else:
                    image = np.concatenate((image, crop), axis=1)
            else:
                if crop_position_y == 0:
                    image = np.concatenate((image, 128 * np.ones((crop.shape[0], image.shape[1], image.shape[2]), dtype=image.dtype)), axis=0)

                crop_top_index = crop_position_x * MAX_IMAGE_SIZE_JAI
                crop_left_index = crop_position_y * MAX_IMAGE_SIZE_JAI

                image[crop_top_index:, crop_left_index:crop_left_index+crop.shape[1]] = crop

            images[i] = image

    # Save final merged images
    im0 = Image.fromarray(images[0])
    im0.save(in_dir + "/jpegai/rec_dec/VM_0" + basename_0 + ".png")
    im1 = Image.fromarray(images[1])
    im1.save(in_dir + "/jpegai/rec_dec/VM_1" + basename_0 + ".png")
    im2 = Image.fromarray(images[2])
    im2.save(in_dir + "/jpegai/rec_dec/VM_2" + basename_0 + ".png")

    # Convert PNG image to RGBp (with ImageMagick)
    subprocess.run(shlex.split("convert " + in_dir + "/jpegai/rec_dec/VM_[02]" + basename_0 + ".png -interlace plane RGB:" + in_dir + "/jpegai/rec_dec/VM_0" + basename_0 + ".rgb"), shell=False, check=True)

    vpcc_dir = os.path.join(os.path.dirname(__file__), '../3rd_party/v-pcc')
    # Define V-PCC arguments
    encoder_args = (" --configurationFolder=" + vpcc_dir + "/cfg/"
                    " --colorTransform=0"
                    " --profileCodecGroupIdc=3"
                    " --nbThread=8"
                    " --config=" + vpcc_dir + "/cfg/ctc-common.cfg"
                    " --config=" + vpcc_dir + "/cfg/vtm-all-intra.cfg"
                    " --config=" + vpcc_dir + "/cfg/base_" + str(bit_depth) + "_pc.cfg"
                    " --config=" + vpcc_dir + "/cfg/ctc-r5.cfg"
                    " --attributeVideo444=1"
                    " --attributeBGFill=1"
                    " --uncompressedDataPath=" + in_filename + ".geo_dec_lowres.ply"
                    " --compressedStreamPath=" + in_dir + "/v-pcc_dump/test.bin"
                    " --reconstructedDataPath=" + in_filename + ".geo_dec_col_dec_lowres.ply"
                    " --minimumImageWidth=" + str(bbox+64) + ""
                    " --minimumImageHeight=" + str(bbox/2) + ""
                    " --colormapPath=" + in_dir + "/jpegai/rec_dec/VM_0" + basename_0 + ".rgb"
                    " --reconstructPC=1"
                    " &> " + in_dir + "/v-pcc_dump/alloutput.txt")

    if not os.path.exists(os.path.join(in_dir, "v-pcc_dump")):
        os.makedirs(os.path.join(in_dir, "v-pcc_dump"))
        
    # Run V-PCC
    subprocess.run(shlex.split(vpcc_dir + "/PccAppEncoder" + encoder_args), shell=False, check=True)


def image_encoding(env_dir, in_dir, rate_idx, cuda):
    """2D image encoding with JPEG AI VM."""
    jpegai_dir = os.path.join(os.path.dirname(__file__), '../3rd_party/jpeg_ai')

    if not os.path.exists(os.path.join(in_dir, "jpegai")):
        os.makedirs(os.path.join(in_dir, "jpegai"))

    if rate_idx == 0:
        target_bpps = 12
    elif rate_idx == 1:
        target_bpps = 25
    elif rate_idx == 2:
        target_bpps = 50
    elif rate_idx == 3:
        target_bpps = 75
    elif rate_idx == 4:
        target_bpps = 100
    else:
        raise ValueError("Color rate idx must be within the range [0-4].")

    if cuda:
        use_gpu = "--gpu_greedy --gpu_ids 0"
    else:
        use_gpu = "--only_cpu --cpu_threads_limit 8"

    crops_dir = os.path.join(in_dir, "color_crops")
    png_files = ' '.join([x.split("/")[-1] for x in glob.glob(crops_dir + "/[0-9][0-9]-[0-9][0-9]_[01]0000_TE*.png")])
    
    # Define JPEG AI arguments
    for png_file in png_files.split():
        encoder_args = (" --cfg ./cfg/tools_on.json ./cfg/oper_point/hop.json"
                        " --imgs " + png_file + ""
                        " --in_dir " + crops_dir + ""
                        " --out_dir " + in_dir + "/jpegai/"
                        " --coding_type enc"
                        " --store_rec 0"
                        " --calc_encoder_metrics 0"
                        " --only_base_config"
                        " --no_per_ratepoint_config 1"
                        " " + use_gpu + ""
                        " -target_bpps " + str(target_bpps) + "")

        subprocess.run(shlex.split("conda run -n " + env_dir + " CUDA_VISIBLE_DEVICES=0 python -m src.reco.scripts.eval" + encoder_args), shell=False, check=True, cwd=jpegai_dir)


def image_decoding(env_dir, in_dir, rate_idx, cuda):
    """2D image decoding with JPEG AI VM."""
    jpegai_dir = os.path.join(os.path.dirname(__file__), '../3rd_party/jpeg_ai')

    if rate_idx == 0:
        target_bpps = 12
    elif rate_idx == 1:
        target_bpps = 25
    elif rate_idx == 2:
        target_bpps = 50
    elif rate_idx == 3:
        target_bpps = 75
    else:
        target_bpps = 100

    if cuda:
        use_gpu = "--gpu_greedy --gpu_ids 0"
    else:
        use_gpu = "--only_cpu --cpu_threads_limit 8"

    png_files = ' '.join([os.path.split(x)[1].replace("VM_", "")[:-8] + "0x0_8bit_p444.png" for x in glob.glob(os.path.join(in_dir, "jpegai", "bit", "VM_[0-9][0-9]-[0-9][0-9]_[01]0000_TE*.bits"))])

    # Define JPEG AI arguments
    decoder_args = (" --cfg ./cfg/tools_on.json ./cfg/oper_point/hop.json"
                    " --imgs " + png_files + 
                    " --in_dir " + in_dir + ""
                    " --out_dir " + in_dir + "/jpegai/"
                    " --coding_type dec"
                    " --calc_decoder_metrics 0"
                    " --only_base_config"
                    " --no_per_ratepoint_config 1"
                    " " + use_gpu + ""
                    " -target_bpps " + str(target_bpps) + "")
    
    subprocess.run(shlex.split("conda run -n " + env_dir + " CUDA_VISIBLE_DEVICES=0 python -m src.reco.scripts.eval" + decoder_args), shell=False, check=True, cwd=jpegai_dir)


