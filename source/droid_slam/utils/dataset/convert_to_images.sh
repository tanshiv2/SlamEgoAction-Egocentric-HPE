#!/bin/bash

# Check if the user provided an argument
if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <root-folder>"
    exit 1
fi

# Root folder where MP4 files are stored (Passed as an argument)
ROOT_FOLDER="$1"

# Check if the folder exists
if [ ! -d "$ROOT_FOLDER" ]; then
    echo "Error: Folder '$ROOT_FOLDER' does not exist."
    exit 1
fi

# Output folder (inside the root folder)
OUTPUT_FOLDER="$ROOT_FOLDER/frames_nth"
[ -d "$OUTPUT_FOLDER" ] && rm -rf "$OUTPUT_FOLDER"/*

# Define the folder containing MP4 files (Change this if needed)
VIDEO_FOLDER="$ROOT_FOLDER"

# Create output folder if it doesn't exist
mkdir -p "$OUTPUT_FOLDER"

# Loop through all MP4 files in the folder
for video in "$VIDEO_FOLDER"/*.mp4; do
    # Skip if no MP4 files are found
    [ -e "$video" ] || continue

    # Extract filename without extension
    filename=$(basename -- "$video")
    folder_name="${filename%.*}"
    if [[ "$filename" != *Pelvis* ]]; then
        continue
    fi

    # Create a new folder inside OUTPUT_FOLDER with the video name
    mkdir -p "$OUTPUT_FOLDER/${folder_name}"

    # Convert MP4 to images and save inside the new folder
    # frame rate is used from metadata, frame rate is 29.97
    # ffmpeg -i "$video" -q:v 2 -frames:v 2000 "$OUTPUT_FOLDER/${folder_name}_2k/%05d.jpg"
    python droid_slam/utils/dataset/load_segments.py --datapath=$video --output="$OUTPUT_FOLDER/${folder_name}"

    echo "✅ Converted $video -> $OUTPUT_FOLDER/${folder_name}/"
done

echo "🎉 All videos processed!"
