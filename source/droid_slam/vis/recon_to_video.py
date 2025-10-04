import numpy as np
import matplotlib.pyplot as plt
import argparse
import cv2
import os


def convert(image_path):
    output_folder = os.path.dirname(image_path)
    # Load the .npy file
    reconstructed_images = np.load(image_path)  # Shape: (num_frames, H, W, C)

    # Display a few images
    # for i in range(5):  # Show first 5 images
    #     plt.imshow(reconstructed_images[i])  # Assuming RGB images
    #     plt.title(f"Frame {i}")
    #     plt.axis("off")
    #     plt.show()

    # Define video parameters
    output_path = os.path.join(output_folder, "output_video.avi")
    fps = 15  # Adjust as needed
    frame_size = (reconstructed_images.shape[3], reconstructed_images.shape[2])  # (width, height)

    # Define video writer
    fourcc = cv2.VideoWriter_fourcc(*'DIVX')  # Codec
    # fourcc = cv2.VideoWriter_fourcc(*'XVID')

    video_writer = cv2.VideoWriter(output_path, fourcc, fps, frame_size)

    # Write frames to video
    for frame in reconstructed_images:
        frame = np.transpose(frame, (1, 2, 0)).astype(np.uint8)
        # frame = cv2.imread(frame)
        # frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)  # Convert RGB to BGR for OpenCV
        video_writer.write(frame)
        # cv2.imshow("Test Frame", frame)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()

    # Release the writer
    video_writer.release()
    print(f"Video saved as {output_path}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recon_path", type=str, help="path to image directory")
    args = parser.parse_args()
    convert(args.recon_path)
