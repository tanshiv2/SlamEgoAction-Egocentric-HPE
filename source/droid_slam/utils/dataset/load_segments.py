import cv2
import torch
import numpy as np
from pathlib import Path
import argparse

def load_and_save_segmented_video_frames(
    video_path,
    output_dir,
    chunk_duration_sec=5,
    subsample=3,
    frame_size=(224, 224)
):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_per_chunk = int(round(chunk_duration_sec * fps))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_idx = 0
    chunk_idx = 0

    while frame_idx + frames_per_chunk <= total_frames:
        frames = []
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        read_count = 0

        while read_count < frames_per_chunk:
            ret, frame = cap.read()
            if not ret:
                break
            if read_count % subsample == 0:
                # resized = cv2.resize(frame, frame_size)
                frames.append(frame)
            read_count += 1

        if len(frames) == frames_per_chunk // subsample:
            # Create folder for this chunk
            chunk_folder = output_dir / f"chunk_{chunk_idx:03d}"
            chunk_folder.mkdir(exist_ok=True)

            for i, img in enumerate(frames):
                out_path = chunk_folder / f"{i:03d}.png"
                cv2.imwrite(str(out_path), img)
        else:
            print(f"Skipping chunk {chunk_idx}, insufficient frames ({len(frames)}).")

        frame_idx += frames_per_chunk
        chunk_idx += 1

    cap.release()
    print(f"Saved {chunk_idx} chunk folders to {output_dir}")


def save_every_nth_frame(
    video_path,
    output_dir,
    subsample=3,
    frame_size=(224, 224)
):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    global_frame_counter = 0
    saved_frame_counter = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if global_frame_counter % subsample == 0:
            # Optional: resize
            # frame = cv2.resize(frame, frame_size)
            out_path = output_dir / f"{saved_frame_counter:05d}.jpg"
            cv2.imwrite(str(out_path), frame)
            saved_frame_counter += 1

        global_frame_counter += 1

    cap.release()
    print(f"Saved {saved_frame_counter} frames to {output_dir}")



def save_all_segmented_frames_flat(
    video_path,
    output_dir,
    chunk_duration_sec=5,
    subsample=3,
    frame_size=(224, 224)
):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_per_chunk = int(round(chunk_duration_sec * fps))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_idx = 0
    global_frame_counter = 0
    chunk_idx = 0

    while frame_idx + frames_per_chunk <= total_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        read_count = 0

        while read_count < frames_per_chunk:
            ret, frame = cap.read()
            if not ret:
                break
            if read_count % subsample == 0:
                # resized = cv2.resize(frame, frame_size)
                out_path = output_dir / f"{global_frame_counter:05d}.jpg"
                cv2.imwrite(str(out_path), frame)
                global_frame_counter += 1
            read_count += 1

        frame_idx += frames_per_chunk
        chunk_idx += 1
        print(f"Loaded chunk number {chunk_idx}")

    cap.release()
    print(f"Saved {global_frame_counter} frames to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datapath", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(args)

    # save_all_segmented_frames_flat(
    #     args.datapath,
    #     args.output,
    #     chunk_duration_sec=5,
    #     subsample=1
    # )

    save_every_nth_frame(
        args.datapath,
        args.output,
        # chunk_duration_sec=5,
        subsample=3
    )
