#!/bin/bash

export CUDA_VISIBLE_DEVICES="" # Use GPU 1
export FULL_RUN=false

declare -A subject_names
subject_names=(
    ["subject001"]="CABBerken"
    ["subject010"]="CABLorena"
    ["subject011"]="CABRayan"
)

BASE_DIR="data_dir/egosimreal_videos"
for subject in subject001 subject010 subject011; do
    for sequence in "$BASE_DIR/$subject"/*; do
        for item in Pelvis; do
            seq_name=$(basename "$sequence")
            # if [ "$seq_name" = "s1" ] || [ "$seq_name" = "s3" ]; then
            #     echo "Skipping sequence: $seq_name"
            #     continue
            # fi

            # output path ==> reconstructions/experiments_<exp_name>/batch_size_<batch_size>/$subject/$seq_name/Pelvis_anonymized/
            slam_output_path="reconstructions/experiments_max_age_25_overlap/batch_size_800/$subject/$seq_name/Pelvis_anonymized/"

            name="${subject_names[$subject]}"
            # path to segmented ground truth SMPL human pose
            smpl_gt_dir="gt_path/$name/$seq_name"

            # path to Egosim multi-camera prediction
            smpl_chunks_dir="labelled_test_data_path/$name/$seq_name"
            
            echo "Running align_to_smpl script..."
            python slam_ego_action/optim.py \
             --slam_output_path=$slam_output_path \
             --smpl_chunks_dir=$smpl_chunks_dir \
             --save_path_prefix="reconstructions/align_to_smpl_batch_800_overlap_max_age_25_yaw_exp"
        done
    done
done

#            #  --smpl_gt_dir=$smpl_gt_dir \
