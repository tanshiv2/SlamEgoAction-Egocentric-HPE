#!/bin/bash

export CUDA_VISIBLE_DEVICES=0 # Use GPU 1

# BASE_DIR="data_dir/HumanEva/S2"

# # Loop through each subdirectory in BASE_DIR
# for sub_sequence in "$BASE_DIR"/*/; do
#     # Remove trailing slash from subfolder path
#     sub_sequence=${sub_sequence%/}
    
#     echo "Running evaluation script... $sub_sequence"
    
#     python evaluation_scripts/get_syn_metrics.py --datapath=$sub_sequence --weights=droid.pth --disable_vis $@
# done

BASE_DIR="data_dir/HumanEva_EgoSimCABSplitPart1"
for subject in "$BASE_DIR"/*; do
# for subject in S2; do
    # for sequence in "$BASE_DIR/$subject"/*; do
    for sequence in "$subject"/*; do
        echo "Running evaluation script... $sequence"
        python evaluation_scripts/get_syn_metrics.py --datapath=$sequence --weights=droid.pth --disable_vis $@
        # done
    done
done

# python evaluation_scripts/evaluate_syn_metrics.py --csv_file=HumanEva.csv