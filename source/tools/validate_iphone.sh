#!/bin/bash

export CUDA_VISIBLE_DEVICES=0 # Use GPU 1

IPHONE_PATH=data_dir/iphone/frames/iphone_loop

echo "Running evaluation script..."
python evaluation_scripts/validate_iphone.py --datapath=$IPHONE_PATH --weights=droid.pth --disable_vis $@

done