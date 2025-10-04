#!/bin/bash

export CUDA_VISIBLE_DEVICES=1 # Use GPU 1
export FULL_RUN=false
export METRICS_ONLY=false

# Initialize an array for arguments
ARGS=()


declare -A subject_names
subject_names=(
    ["subject001"]="CABBerken"
    ["subject010"]="CABLorena"
    ["subject011"]="CABRayan"
)


# Check if a specific argument is passed
for arg in "$@"; do
    if [ "$arg" == "--full_run" ]; then
        FULL_RUN=true
    elif [ "$arg" == "--metrics_only" ]; then
        METRICS_ONLY=true
    else
        ARGS+=("$arg")
        # Add arguments to the ARGS array except --full_run
    fi
done

BASE_DIR="data_dir/egosimreal_videos"
for subject in subject001 subject010 subject011; do
    for sequence in "$BASE_DIR/$subject"/*; do
        # seq_name=$(basename "$sequence")
        # if [ "$seq_name" = "s1" ] || [ "$seq_name" = "s3" ]; then
        #     echo "Skipping sequence: $seq_name"
        #     continue
        # fi
        for item in Pelvis; do
        # for item in LeftKnee; do
        # for item in LeftHand RightHand; do
            # GROUND_TRUTH=$(find "$sequence" -type f -name "smplx_*_tracked_${item}.txt" | head -n 1)
            # echo $GROUND_TRUTH
            FRAMES="$sequence/frames"
            
            # Check if directory exists
            if [ "$FULL_RUN" = false ]; then
                EGOREAL_PATH="$FRAMES/${item}_anonymized_2k/"
                # UNCOMMENT IF WANT TO CREATE SMALLED DIRECTORIES FROM FULL SEQUENCE DIRECTORY
                # if [ ! -d "$EGOREAL_PATH" ]; then
                #     mkdir -p "$EGOREAL_PATH"
                #     SRC_PATH="data_dir/egosimreal/subject001/frames/${item}_anonymized"
                #     ls $SRC_PATH | sort | head -n 2000 | xargs -I {} cp $SRC_PATH/{} $EGOREAL_PATH
                #     echo "Created directory: $EGOREAL_PATH"
                # else
                #     echo "Processing path: $EGOREAL_PATH"
                # fi
            else
                EGOREAL_PATH="$FRAMES/${item}_anonymized"
            fi
            name="${subject_names[$subject]}"
            seq_name=$(basename "$sequence")
            GROUND_TRUTH="gt_path/$name/$seq_name"
            if [ "$METRICS_ONLY" = false ]; then
                ps aux | grep -E 'Tl' | grep "$(whoami)" | grep validate_egoreal | awk '{print $2}' | xargs -r kill -9
                echo "Running evaluation script..."
                python evaluation_scripts/validate_egoreal.py --datapath=$EGOREAL_PATH --ground_truth=$GROUND_TRUTH --weights=droid.pth --disable_vis "${ARGS[@]}"
            fi
            python evaluation_scripts/get_gt_metrics.py --datapath=$EGOREAL_PATH --ground_truth=$GROUND_TRUTH --weights=droid.pth --disable_vis "${ARGS[@]}"
            # python evaluation_scripts/validate_egoreal.py --datapath=$FRAMES --ground_truth=$GROUND_TRUTH --weights=droid.pth --disable_vis $@
        done
    done
done
