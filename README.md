# Vision based Human Pose Estimation and Scene Tracking using Body-Worn cameras
We localize a human at an unknown location and accurately estimate human trajectory using 6 body worn cameras. This project combines [DROID-SLAM](https://arxiv.org/abs/2108.10869) with [EgoSim](https://siplab.org/projects/EgoSim) and works on the [MultiEgoView](https://dataset.egosim.inf.ethz.ch/) dataset

<div style="display: flex; justify-content: space-around;">
  <div>
    <img src="demo/demo.gif" width="400"/>
    <img src="demo/demo_2.gif" width="400"/>
  </div>
</div>

## Prerequisites
### Environment setup
1. Setting up CUDA-11.3
   
   Download CUDA-11.3 from [NVIDIA](https://developer.nvidia.com/cuda-11.3.0-download-archive)
   
   Set system paths to cuda 11.3 location
   ```Bash
   export PATH=<path_to_cuda>/bin:$PATH
   export LD_LIBRARY_PATH=<path_to_cuda>/lib64:$LD_LIBRARY_PATH
   ```
   Optionally add these lines in bashrc and execute for permanent change
2. Create conda environment
   ```Bash
   conda env create -f slamegofix.yml
   conda activate slamegoaction
   pip install   torch==1.10.0+cu113   torch-scatter==2.1.2   torchvision==0.11.1+cu113   torchaudio==0.10.0   torchmetrics   --extra-index-url https://download.pytorch.org/whl/cu113

   # make sure you're in the code directory
   pip install thirdparty/lietorch
   python setup.py install
   ```
3. setup wandb: change username and project in all main method files before running

## Dataset and models
1. Comment and uncomment dataset creating process
   - SMPL mesh vertex tracking over full sequence
   - Interpolate SMPL-X to different number of frames
   ```Bash
   # Change DEST_DIR before executing script
   ./source/droid_slam/utils/dataset/create_egosimreal.sh
   ```
2. Download pretrained model [droid.pth](https://drive.google.com/file/d/1PpqVt1H4maBa_GbPJp4NwxRsd9jk-elh/view) by DROID-SLAM authors
3. SMPL-X
   Download [SMPL-X](https://smpl-x.is.tue.mpg.de/) body model and place in <path_to_code>/smplx/data/models
   
   Change self.smplx_model_path in source/slam_ego_action/model.py
   

# DROID-SLAM

There are multiple configurations in which DROID-SLAM can be run:

1. For 2k frames
2. Full run with batch size: Divides the output into seperate batches
3. Full run with batch size and overlap: Divides frames into overlapping windows and performs overlap alignment
```Bash
cd source
conda activate droidenv
./tools/validate_egoreal.sh --batch_size 1200 --frame_overlap 300 --full_run

# Reconstructions saved in source/reconstructions/
outputs should contain
- pred_Pelvis.npz - numpy file with timestamps, positions and orientations (quaternion)
- trajx-x_map.jpg - overlap graph with metrics
- trajx_x_raw.jpg - overlap graph showing reference and estimated trajectory

```


# Main method
1. Change DROID-SLAM reconstruction folder to use prediction
```Bash
cd source
conda activate droidenv
 ./tools/run_slam_ego_action.sh --load_eval_config egoaction/config/slam_ego_action.yml
```
2.  Change datapaths for EgoSim predictions and GT:
    source/egoaction/config/slam_ego_action.yml
2. Run method
```Bash
cd source
conda activate droidenv
 ./tools/run_slam_ego_action.sh --load_eval_config egoaction/config/slam_ego_action.yml


```

3. Run metrics - change reconstruction path for use the correction output from Step 2
```Bash
python slam_ego_action/model.py --load_eval_config egoaction/config/slam_ego_action.yml
```

4. To view plotting results, change file paths are run
```Bash
python source/slam_ego_action/utils/plotting.py
```

