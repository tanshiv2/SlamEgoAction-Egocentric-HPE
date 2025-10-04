#!/bin/bash

# URL of the dataset index (e.g., a directory listing on a server)
BASE_URL="https://dataset.egosim.inf.ethz.ch/EgoSimReal/"


# for item in subject001; do
# for item in subject001 subject002 subject003 subject004 subject005 subject006 subject007; do
for item in subject001 subject010 subject011; do
    # Destination folder for downloads
    DEST_DIR="data_dir/egosimreal_videos"
    # change this, add !
    # if [ ! -d "$DEST_DIR/$item" ]; then
    if [ -d "$DEST_DIR/$item" ]; then
        # folder_name="${item}.tar"
        # rm -rf "$DEST_DIR/$folder_name"
        # echo "      Started creating $item"
        # echo "      Downloading $folder_name..."
        # wget -P $DEST_DIR "$BASE_URL$folder_name"
        # echo "      Download complete: $DEST_DIR/$folder_name"
        # echo "      ========================================================="
        # tar -xvf "$DEST_DIR/$folder_name" -C $DEST_DIR
        # rm -rf "$DEST_DIR/$folder_name"
        # echo "      Extracted and deleted: $item..."
        # echo "      ========================================================="
        echo "      Converting videos to frames..."
        for subfolder in "$DEST_DIR/$item"/*; do
            # Check if it is a directory
            if [ -d "$subfolder" ]; then
                # FRAMES=$(ffmpeg -i "$subfolder/LeftHand_anonymized.mp4" -map 0:v:0 -c copy -f null - 2>&1 | grep "frame=" | tail -n 1 | awk '{print $1}' | cut -d '=' -f 2)
                # echo "      This subject has $FRAMES in $subfolder sequence"
                echo "      Processing folder: $subfolder"
                ./droid_slam/utils/dataset/convert_to_images.sh $subfolder
                # rm -rf "$subfolder/"*.mp4 && echo "      Deleted videos"
            fi
        done
        echo "Finished creating $item"
    fi
    # for subfolder in "$DEST_DIR/$item"/*; do
    #     # Check if it is a directory
    #     if [ -d "$subfolder/frames" ]; then
    #         DURATION=$(ffprobe -i "$subfolder/LeftHand_anonymized.mp4" -show_entries format=duration -v quiet -of csv="p=0")
    #         FRAMES=$(echo "scale=0; $DURATION * 29.97 / 1" | bc)
    #         echo "      This subject has $FRAMES in $subfolder sequence"
    #         echo "      Creating interpolated smplx npz file for: $subfolder"
    #         python droid_slam/utils/smpl/interpolate_smpl.py --datapath=$subfolder --frames=$FRAMES
    #         if [ -f "$subfolder/smplx_$FRAMES.npz" ]; then
    #             python droid_slam/utils/smpl/track_vertex.py --datapath="$subfolder/smplx_$FRAMES.npz"
    #             rm -rf "$subfolder/"*.mp4 && echo "      Deleted videos"
    #         else
    #             echo "      interpolated smplx not generated correctly: $subfolder/smplx_$FRAMES.npz does not exist"
    #         fi
    #     else
    #         echo "      frames folder does not exist!"
    #     fi
    # done
    # ls "$DEST_DIR/$item/s1/"*.mp4
done