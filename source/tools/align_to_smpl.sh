#!/bin/bash

export CUDA_VISIBLE_DEVICES=0 # Use GPU 1
export FULL_RUN=false

declare -A subject_names
subject_names=(
    ["subject001"]="CABBerken"
    ["subject010"]="CABLorena"
    ["subject011"]="CABRayan"
)

BASE_DIR="egosimreal"
for subject in subject001 subject010 subject011; do
    for sequence in "$BASE_DIR/$subject"/*; do
        for item in Pelvis; do
            seq_name=$(basename "$sequence")
            slam_output_path="reconstructions/experiments/$subject/$seq_name/Pelvis_anonymized_2k/pred_Pelvis.npz"
            name="${subject_names[$subject]}"
            smpl_gt_dir="gt_path/$name/$seq_name"
            smpl_chunks_dir="labelled_test_data_path/$name/$seq_name"
            
            echo "Running align_to_smpl script..."
            python source/droid_slam/utils/smpl/align_to_smpl.py \
             --slam_output_path=$slam_output_path \
             --smpl_gt_dir=$smpl_gt_dir \
             --smpl_chunks_dir=$smpl_chunks_dir \
             --save_path_prefix="source/reconstructions/align_to_smpl"
        done
    done
done
