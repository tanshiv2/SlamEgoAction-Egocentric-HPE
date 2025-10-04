#!/bin/bash

DEST_DIR="data_dir/HumanEva_EgoSimCABSplitPart1"

for subject in "$DEST_DIR"/*; do
    for sequence in "$subject"/*; do
        python droid_slam/utils/dataset/generate_HumanEva.py --datapath=$sequence

    done
done

