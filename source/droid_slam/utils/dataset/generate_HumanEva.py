import pandas as pd
import os
from pathlib import Path
import argparse

# Function to filter only filenames containing "socket1"
def filter_socket(filenames, num):
    return ";".join([f for f in filenames.split(";") if f"socket{num}" in f])

def generate_gt(datapath, socket_num):
    # Load CSV file into a DataFrame
    df = pd.read_csv(os.path.join(datapath, 'airsim_rec_v2.csv'),
                    delimiter="\t")
    print(datapath)
    print(df.columns)
    path = Path(datapath)
    result = f"HumanEva#{path.parts[-2]}"
    # print(result)
    df = df[df["VehicleName"] == result]
    # print(df)


    gt_df = df[["TimeStampMs", 
            f"POS_X_CAM{socket_num}", f"POS_Y_CAM{socket_num}", f"POS_Z_CAM{socket_num}",
            f"Q_X_CAM{socket_num}", f"Q_Y_CAM{socket_num}", f"Q_Z_CAM{socket_num}", f"Q_W_CAM{socket_num}"]]
    
    # print(gt_df)
    
    # Convert position columns from cm to meters
    gt_df[[f"POS_X_CAM{socket_num}", f"POS_Y_CAM{socket_num}", f"POS_Z_CAM{socket_num}"]] /= 100
    gt_df.to_csv(os.path.join(datapath, f"socket{socket_num}_gt.txt"), sep=" ", index=False, header=False)  # Append data without index and default header

    df['ImageFile'] = df['ImageFile'].apply(lambda x: filter_socket(x, socket_num))

    print(f"Created ground truth for {datapath}: socket {socket_num}")


    # t_df.to_csv(os.path.join(datapath, f"socket{socket_num}_timestamps.txt"), sep=" ", index=False, header=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datapath")
    args = parser.parse_args()
    for i in range(1,7):
        generate_gt(datapath=args.datapath, socket_num=i)
    # print(df)



