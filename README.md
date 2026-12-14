# Accelerating Learned Point Cloud Geometry Compression via Rate-Aware Top-K Cardinality Prediction

An ExtraTrees-based predictor of the point-count scaling factor ρ, built on the JPEG Pleno Point Cloud Coding Verification Model v4.1.

## Adaptive Top-K / learned rho experiments (latent 16)

For the learned rho predictor, training data, LOSO model comparisons, paired
baseline/New model GPU benchmarks, D1/D2 BD metrics and RD plots, start with
**[README_rho_l16.md](README_rho_l16.md)**. It distinguishes the original
42,070-row training set from the 42,200-row adapted model and lists the commands
and required artifacts for reproducing the current results. The VM setup below
is the upstream codec documentation, not the complete experiment workflow.

# Contents

* **Source code**: The full source code in `src` to run and train the VM, both considering geometry-only coding, or geometry and color coding.
* **Trained DL models**: All the trained DL coding models used in the geometry codec can be downloaded from [here](https://drive.google.com/file/d/1Fsp79AdGIFxZwG4zdRZ_c-jCszUGvzb8/view?usp=sharing). Extract and place them in `models`. There are 5 DL coding models trained for different rate-distortion trade-offs (λ = 0.0025, 0.005, 0.01, 0.025, 0.05), and 2 DL super-resolution models trained for different sampling factors (2 and 4), for a total of 7 DL models.
* **Dataset**: Datasets for training the DL models can be downloaded from [here](https://drive.google.com/file/d/1tcBQ1T021EF645T1KbNkVqvbvKM-fed3/view?usp=sharing). It includes training and validation splits, for block sizes 64 and 128, as well as the calibration dataset used to quantize the trained DL coding models.
* **Third-party executables**: The folder `3rd_party` includes the executable of MPEG's Geometry-based Point Cloud Compression (G-PCC) standard reference software version 21, used for coding the coordinates of the latent representation losslessly, and a modified version of MPEG's Video-based Point Cloud Compression (V-PCC) standard reference software version 20, used to project the color data onto a 2D image, as well as the required configuration files.

# Requirements

The prerequisites to run the VM software, and the DL coding models in particular, are:

* Ubuntu Linux 18.04 or later
* CUDA 11.6 or compatible
* [ImageMagick 6.9.7-4](https://github.com/ImageMagick/ImageMagick6/tree/6.9.7-4)

# Instructions for setting up JPEG Pleno PCC Verification Model

1. create conda environment: `conda create -n jpeg_pcc_vm python=3.9`
2. activate environment: `conda activate jpeg_pcc_vm`
3. install PyTorch 1.12 with CUDA 11.6 or compatible: `pip install torch==1.12.0+cu116 torchvision==0.13.0+cu116 torchaudio==0.12.0 --extra-index-url https://download.pytorch.org/whl/cu116`
4. install [MinkowskiEngine 0.5.4](https://github.com/NVIDIA/MinkowskiEngine):
    - `sudo apt install build-essential python3-dev libopenblas-dev`
    - `pip install ninja`
    - `pip install -U git+https://github.com/NVIDIA/MinkowskiEngine --no-deps`
5. install the following dependencies (e.g., using the command: `pip install numpy pandas pillow pyntcloud pybind11 scikit-learn scipy tensorboard torchac torchsummary tqdm`):
    - numpy
    - pandas
    - pillow
    - pyntcloud
    - pybind11
    - scikit-learn
    - scipy
    - tensorboard
    - torchac
    - torchsummary
    - tqdm
6. build C++ libraries:
    - go to directory `src/entropy_coding` and run `make`
7. setup [JPEG AI Verification Model v5.1 or compatible](https://jpeg-git.lx.it.pt/jpegai/vm)
    - Follow the instructions in the JPEG document `ISO/IEC JTC 1/SC 29/WG 1 N100780, JPEG AI Verification Model Software Guidelines, 102nd Meeting – San Francisco, CA,USA – January 2024` to download the source code, and setup the conda environment and dependencies
    - Place the parent folder of the JPEG AI VM source code into the `3rd_party` folder, and rename it `jpeg_ai`

# Usage

The main script `vm.py` is used to encode and decode a PC using the VM codec. The `train.py` and `train_sr.py` scripts are used to train the DL geometry coding model and the geometry SR model, respectively.

## Running the main script:
```
python vm.py [--mode {geo,color,geo_color}] [--cuda] {compress,decompress} [OPTIONS]
```

The argument `--mode`, used before the `{compress,decompress}` command, is used to indicate wheter to code only the geometry, only the color (providing a previously coded geometry), or both geometry and color.

The flag `--cuda`, used before the `{compress,decompress}` command, should be given to run on GPU. Otherwise, the codec will run on CPU only.

The flag `--non_quantized`, used before the `{compress,decompress}` command, is used to indicate that the DL coding models are not quantized. By default, it is assumed that the quantized DL coding models are used.

## Encoding a Point Cloud:
```
usage: vm.py [--mode {geo,color,geo_color}] [--cuda] [--non_quantized] compress [-h] [--helpfull] -i INPUT_FILE -r {0,1,2,3,4} -o OUTPUT_DIR
                      [--model_dir MODEL_DIR] [--blk_size BLK_SIZE] [--q_step Q_STEP] [--scale SCALE] [--lossless_geo] [--with_pruning] [--keep_intermediate_files]
                      [--topk_metric {d1,d2}] [--use_legacy_topk] [--max_topk MAX_TOPK] [--topk_patience TOPK_PATIENCE]
                      [--use_super_res] [--sr_model_dir SR_MODEL_DIR]
                      [--jpegai_env JPEGAI_ENV] [--color_rate_idx {0,1,2,3,4}] [--dec_geo_dir DEC_GEO_DIR]

Reads a Point Cloud PLY file, compresses it, and writes the bitstream file.

mandatory arguments:
  -i INPUT_FILE         Input Point Cloud filename (.ply).
  -r {0,1,2,3,4}        Rate index for geometry coding: 0 - Lowest rate; 4 - Highest rate. (default: 4)
  -o OUTPUT_DIR         Directory where the compressed Point Cloud will be saved.

optional arguments:
  -h, --help            show this help message and exit
  --helpfull            show full help message and exit
  --model_dir MODEL_DIR
                        Path to the DL coding model checkpoint. (default: ../models/Codec_quantized/)

geometry coding parameters:
  --blk_size BLK_SIZE   Size of the 3D coding block units. (default: 128)
  --q_step Q_STEP       Explicit quantization step. (default: 1)
  --scale SCALE         Down-sampling scale. (default: 1)
  --lossless_geo        Use residual encoding method to compress geometry losslessly. (default: False)
  --with_pruning        Use voxel pruning in the decoder for lower complexity. (default: False)
  --keep_intermediate_files
                        Keep intermediate PLY and PNG files for debugging. (default: False)

top-k optimization parameters
  --topk_metric {d1,d2} Metric to use for the optimized Top-k binarization. Available: 'd1', 'd2'. (default: d1)
  --use_legacy_topk     Use legacy method for top-k optimization algorithm with full search. (default: False)
  --max_topk MAX_TOPK   Define the maximum factor used by the Top-K optimization algorithms. (default: 10)
  --topk_patience TOPK_PATIENCE
                        Define the patience for early stopping in the Top-K optimization algorithms. (default: 5)

geometry super-resolution parameters:
  --use_super_res       Use Basic Upsampling (False) or Super-Resolution - SR (True). (default: False)
  --sr_model_dir SR_MODEL_DIR
                        Path to the DL SR model checkpoint. (default: ../models/SR/)

color coding parameters
  --jpegai_env JPEGAI_ENV
                        Name of the JPEG AI VM conda environment. (default: jpeg_ai_vm)
  --color_rate_idx {0,1,2,3,4}
                        JPEG AI VM rate index for color coding: 0 - 0.12 bpp; 1 - 0.25 bpp; 2 - 0.50 bpp; 3 - 0.75 bpp; 4 - 1.00 bpp. (default: 4)
  --dec_geo_dir DEC_GEO_DIR
                        Path to the already decoded geometry (PLY file), in case of color coding only. (default: None)

```

Usage examples:
```
python vm.py --mode geo compress -i ../test_data_path/House_without_roof_00057_vox12.ply -r 4 -o ../results/SF1/R04
```
```
python vm.py --mode geo_color --cuda compress -i ../test_data_path/boxer_viewdep_vox12.ply -r 2 -o ../results/SF2/R02 --blk_size 256 --scale 2 --color_rate_idx 1
```
```
python vm.py --mode color --cuda compress -i ../test_data_path/RWT130.ply -r 1 -o ../results/SF1/R01 --color_rate_idx 0 --dec_geo_dir ../results/SF1/R01/RWT130/RWT130.geo.gz.geo_dec.ply
```
```
python vm.py --mode geo --cuda compress -i ../test_data_path/soldier_vox10_0690.ply -r 4 -o ../results/SF4+SR/R04 --scale 4 --use_super_res
```

Generated files:
* Bitstream files:
    - *.geo.gz: Geometry bitstream
    - jpegai/bit/*.bits: Color bitstreams
    - metadata.txt: File containing metadata for color coding
* Logs:
    - bitstream_stats.log: Bitrate results
    - time_stats: Coding time results
    - jpegai/log: JPEG AI coding logs
    - v-pcc_dump: V-PCC projection logs
* Intermediate reconstruction files:
    - *.geo_enc.ply: Geometry reconstructed at the encoder
    - *.col_enc.ply: Recolored geometry from `*.geo_enc.ply` using the original color
    - *.rgb: RGB images obtained with V-PCC projection
    - *.png: PNG images converted from `*.rgb` images
    - color_crops/*.png: Crops from `*.png` images, with a maximum size of 8K for JPEG AI coding

## Decoding a point cloud:
```
usage: vm.py [--mode {geo,color,geo_color}] [--cuda] [--non_quantized] decompress [-h] [--helpfull] -i INPUT_FILE [--model_dir MODEL_DIR] [--sr_model_dir SR_MODEL_DIR] [--jpegai_env JPEGAI_ENV] [--dec_geo_dir DEC_GEO_DIR]

Reads a bitstream file, decodes the voxel blocks, and reconstructs the Point Cloud.

mandatory arguments:
  -i INPUT_FILE         Input bitstream filename (.gz).

optional arguments:
  -h, --help            show this help message and exit
  --helpfull            show full help message and exit
  --model_dir MODEL_DIR
                        Path to the DL coding model checkpoint. (default: ../models/Codec_quantized/)
  --keep_intermediate_files
                        Keep intermediate PLY and PNG files for debugging. (default: False)

geometry super-resolution parameters
  --sr_model_dir SR_MODEL_DIR
                        Path to the DL SR model. (default: ../models/SR/)

color coding parameters
  --jpegai_env JPEGAI_ENV
                        Name of the JPEG AI VM conda environment. (default: jpeg_ai_vm)
  --dec_geo_dir DEC_GEO_DIR
                        Path to the already decoded geometry (PLY file), in case of color decoding only. (default: None)
```

Usage examples:
```
python vm.py --mode geo decompress -i ../results/SF1/R04/House_without_roof_00057_vox12/House_without_roof_00057_vox12.geo.gz" 
```
```
python vm.py --mode geo_color --cuda decompress -i ../results/SF2/R02/boxer_viewdep_vox12/boxer_viewdep_vox12.geo.gz" 
```
```
python vm.py --mode color --cuda decompress -i ../results/SF1/R01/RWT130/RWT130.geo.gz --dec_geo_dir ../results/SF1/R01/RWT130/RWT130.geo.gz.geo_dec.ply
```
```
python vm.py --mode geo --cuda decompress -i ../results/SF4+SR/R04/soldier_vox10_0690/soldier_vox10_0690.geo.gz"
```

Generated files:
* Decoded point cloud:
    - *.geo.gz.dec_final.ply: Decoded point cloud (when coding both geometry and color)
    - *.geo.gz.geo_dec.ply: Decoded point cloud (when coding only geometry)
* Logs:
    - jpegai/log: JPEG AI coding logs
    - v-pcc_dump: V-PCC projection logs
* Intermediate reconstruction files:
    - *.geo.gz.geo_dec_lowres.ply: Low resolution decoded geometry, when using a down-sampling scale > 1
    - *.geo.gz.geo_dec_col_dec_lowres.ply: Low resolution decoded geometry and color
    - jpegai/rec_dec: JPEG AI decoded images

## Training a DL coding model:
```
usage: train.py [-h] [-v] -d TRAIN_DATA --val_data VAL_DATA --model_dir MODEL_DIR [-e EPOCHS] [-n NUM_WORKERS] [--batch-size BATCH_SIZE] [--cuda] [--save] [--seed SEED]
                [--clip_max_norm CLIP_MAX_NORM] [--checkpoint CHECKPOINT] [--logs LOGS] [--num_filters NUM_FILTERS] [--lambda LMBDA] [--fl_alpha FL_ALPHA] [--fl_gamma FL_GAMMA]
                [--patience PATIENCE] [--geo_loss_type {Focal,BCE}] [--with_pruning]

Codec training script.

optional arguments:
  -h, --help            show this help message and exit
  -v, --verbose         Print model summary.
  -d TRAIN_DATA, --train_data TRAIN_DATA
                        Path to training PC data (folder with pickle .pkl files).
  --val_data VAL_DATA   Path to validation PC data (folder with pickle .pkl files).
  --model_dir MODEL_DIR
                        Directory where to save the model checkpoints.
  -e EPOCHS, --epochs EPOCHS
                        Number of epochs (default: 500)
  -n NUM_WORKERS, --num-workers NUM_WORKERS
                        Dataloaders threads (default: 12)
  --batch-size BATCH_SIZE
                        Batch size (default: 16)
  --cuda                Use cuda
  --save                Save model to disk
  --seed SEED           Set random seed for reproducibility
  --clip_max_norm CLIP_MAX_NORM
                        gradient clipping max norm (default: 1.0)
  --checkpoint CHECKPOINT
                        Path to a previous checkpoint for sequential training.
  --logs LOGS           Path to store training logs for TensorBoard.
  --num_filters NUM_FILTERS
                        Number of filters in first convolutional layer (default: 32)
  --lambda LMBDA        Rate-distortion trade-off parameter (default: 0.01)
  --fl_alpha FL_ALPHA   Class balancing weight for Focal Loss (default: 0.5)
  --fl_gamma FL_GAMMA   Focusing weight for Focal Loss (default: 2.0)
  --patience PATIENCE   Patience for early stopping (default: 25)
  --geo_loss_type {Focal,BCE}
                        Type of distortion loss for geometry (default: Focal)
  --with_pruning        Use voxel pruning in the decoder for lower complexity.

```

Usage examples:
```
python train.py -v -d ../dataset/training_data_geo_64/ --val_data ../dataset/validation_data_geo_64/ --model_dir ../models/Codec/0.0025/ --logs ../logs/Codec/0.0025/ --lambda 0.0025 --epochs 500 --batch-size 8 --geo_loss_type Focal --fl_alpha 0.5 --patience 25 --cuda --save 
```
```
python train.py -v -d ../dataset/training_data_geo_64/ --val_data ../dataset/validation_data_geo_64/ --model_dir ../models/Codec/0.005/ --logs ../logs/Codec/0.005/ --lambda 0.005 --epochs 500 --batch-size 8 --geo_loss_type Focal --fl_alpha 0.5 --patience 25 --cuda --save --checkpoint ../models/Codec/0.0025.pth.tar
```

## Training a DL SR model:
```
usage: train_sr.py [-h] [-v] -d TRAIN_DATA --val_data VAL_DATA --model_dir MODEL_DIR [-e EPOCHS] [-n NUM_WORKERS] [--batch-size BATCH_SIZE] [--cuda] [--save] [--seed SEED]
                    [--clip_max_norm CLIP_MAX_NORM] [--logs LOGS] [--num_filters NUM_FILTERS] [--fl_alpha FL_ALPHA] [--fl_gamma FL_GAMMA] [--blk_size BLK_SIZE] [--sfactor SFACTOR]
                    [--patience PATIENCE] [--geo_loss_type {Focal,BCE}]

Super-resolution training script.

optional arguments:
  -h, --help            show this help message and exit
  -v, --verbose         Print model summary.
  -d TRAIN_DATA, --train_data TRAIN_DATA
                        Path to training PC data (folder with pickle .pkl files).
  --val_data VAL_DATA   Path to validation PC data (folder with pickle .pkl files).
  --model_dir MODEL_DIR
                        Directory where to save the model checkpoints.
  -e EPOCHS, --epochs EPOCHS
                        Number of epochs (default: 500)
  -n NUM_WORKERS, --num-workers NUM_WORKERS
                        Dataloaders threads (default: 12)
  --batch-size BATCH_SIZE
                        Batch size (default: 16)
  --cuda                Use cuda
  --save                Save model to disk
  --seed SEED           Set random seed for reproducibility
  --clip_max_norm CLIP_MAX_NORM
                        gradient clipping max norm (default: 1.0)
  --logs LOGS           Path to store training logs for TensorBoard.
  --num_filters NUM_FILTERS
                        Number of filters in first convolutional layer (default: 16)
  --fl_alpha FL_ALPHA   Class balancing weight for Focal Loss (default: 0.5)
  --fl_gamma FL_GAMMA   Focusing weight for Focal Loss (default: 2.0)
  --blk_size BLK_SIZE   Training data block size (default: 64)
  --sfactor SFACTOR     Up-sampling factor (default: 2)
  --patience PATIENCE   Patience for stopping training (default: 25)
  --geo_loss_type {Focal,BCE}
                        Type of distortion loss for geometry (default: Focal)

```

Usage examples:
```
python train_sr.py -v -d ../dataset/training_data_geo_64/ --val_data ../dataset/validation_data_geo_64/ --model_dir ../models/SR/SF_2/ --logs ../logs/SR/SF_2/ --sfactor 2 --blk_size 64 --epochs 500 --batch-size 8 --geo_loss_type Focal --fl_alpha 0.5 --patience 25 --cuda --save
```
```
python train_sr.py -v -d ../dataset/training_data_geo_128/ --val_data ../dataset/validation_data_geo_128/ --model_dir ../models/SR/SF_4/ --logs ../logs/SR/SF_4/ --sfactor 4 --blk_size 128 --epochs 500 --batch-size 4 --geo_loss_type Focal --fl_alpha 0.5 --patience 25 --cuda --save
```

## Quantizing the DL coding models
First, run the `dump_vm.py` script to generate the latents, hyper-latents, and metrics for a calibration dataset. Example:
```
python dump_vm.py compress -i ../dataset/calibration_data_geo/ -o ../data/dump
```
Then, run the `search_quantizer.py` script to quantize the DL coding models. Example:
```
python search_quantizer.py --dumped_data_dir ../data/dump/ --model_dir ../models/Codec --quantized_models_dir ../models/Codec_quantized
```
