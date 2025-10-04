#!/bin/bash

export CUDA_VISIBLE_DEVICES=0 # Use GPU 1

BASE_DIR="data_dir/HumanEva_EgoSimCABSplitPart2"
for subject in "$BASE_DIR"/*; do
# for subject in S2; do
    # for sequence in "$BASE_DIR/$subject"/*; do
    for sequence in "$subject"/*; do
        case "$sequence" in
            *Box_1*|*Box_3*|*Gestures_1*|*Gestures_3*|*Jog_1*)
                continue  # Skip this iteration
                ;;
        esac
        echo "Running evaluation script... $sequence"
        python evaluation_scripts/validate_syn.py --datapath=$sequence --weights=droid.pth --disable_vis $@
        # done
    done
done