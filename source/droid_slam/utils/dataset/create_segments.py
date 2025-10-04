import os
import subprocess
from pathlib import Path
import argparse

def segment_video(input_path: Path, segment_dir: Path):
    segment_dir.mkdir(parents=True, exist_ok=True)
    segment_pattern = str(segment_dir / "out%03d.mp4")
    cmd = [
        "ffmpeg", "-i", str(input_path),
        "-f", "segment", "-segment_time", "5",
        "-reset_timestamps", "1", "-c", "copy",
        segment_pattern
    ]
    subprocess.run(cmd, check=True)

def count_frames(video_path: Path) -> int:
    cmd = [
        "ffprobe", "-v", "error",
        "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=nb_read_frames",
        "-of", "default=nokey=1:noprint_wrappers=1",
        str(video_path)
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return int(result.stdout.strip())

def extract_frames(video_path: Path, output_dir: Path, max_frames=150):
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vframes", str(max_frames), "-q:v", "2",
        str(output_dir / "%05d.png")
    ]
    subprocess.run(cmd, check=True)

def main(video_file: str):
    input_path = Path(video_file)
    segment_dir = Path("segments")
    frame_dir = Path("extracted_frames")

    print(f"Segmenting {input_path.name} into 5-second chunks...")
    segment_video(input_path, segment_dir)

    print("Processing segments...")
    for segment_path in sorted(segment_dir.glob("out*.mp4")):
        name = segment_path.stem
        frame_count = count_frames(segment_path)
        if frame_count >= 150:
            print(f"✔️  {name}: {frame_count} frames → extracting")
            out_folder = frame_dir / name
            extract_frames(segment_path, out_folder, max_frames=150)
        else:
            print(f"❌  {name}: only {frame_count} frames → skipping")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", help="Path to the input video file")
    args = parser.parse_args()

    main(args.video)
