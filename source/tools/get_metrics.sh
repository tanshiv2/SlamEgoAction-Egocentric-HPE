#!/bin/bash

export CUDA_VISIBLE_DEVICES=1 # Use GPU 1
export FULL_RUN=false

# Initialize an array for arguments
ARGS=()

# Check if a specific argument is passed
for arg in "$@"; do
    if [ "$arg" == "--full_run" ]; then
        FULL_RUN=true
    else
        ARGS+=("$arg")  # Add arguments to the ARGS array except --full_run
    fi
done

BASE_DIR="data_dir/egosimreal"
for subject in subject001 subject002 subject003 subject004 subject005 subject006 subject007 subject008 subject009 subject010 subject011 subject012 subject013; do
# for subject in subject005; do
    for sequence in "$BASE_DIR/$subject"/*; do
        # for item in RightKnee; do
        # for item in LeftKnee; do
        for item in Head Pelvis LeftKnee RightKnee LeftHand RightHand; do
            GROUND_TRUTH=$(find "$sequence" -type f -name "smplx_*_tracked_${item}.txt" | head -n 1)
            echo $GROUND_TRUTH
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
            echo "Running metrics script..."
            python evaluation_scripts/get_metrics.py --datapath=$EGOREAL_PATH --ground_truth=$GROUND_TRUTH --weights=droid.pth --disable_vis "${ARGS[@]}"
        done
    done
    # python evaluation_scripts/validate_egoreal.py --datapath=$FRAMES --ground_truth=$GROUND_TRUTH --weights=droid.pth --disable_vis $@
done

python evaluation_scripts/evaluate_metrics.py --csv_file=egosimreal.csv