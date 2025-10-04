import pandas as pd
import argparse
import logging
from datetime import datetime
import os

limb_mapping = {
    1: "Pelvis",
    2: "Head",
    3: "LeftHand",
    4: "RightHand",
    5: "LeftKnee",
    6: "RightKnee"
}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_file", required=True)
    args = parser.parse_args()

    # Generate log file name with timestamp
    log_file_location = f"results/metrics_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file_location),  # Log to file
            logging.StreamHandler()  # Print to console
        ]
    )
    logging.info(f"Logging started. Saving logs to {log_file_location}")
    csv_file = os.path.join('results', args.csv_file)

    if os.path.exists(csv_file):
        df = pd.read_csv(csv_file)
        logging.info(f"CSV file {csv_file} found. Loading existing data...")

        # Map numerical limb values to names
        df["Limb"] = df["Limb"].map(limb_mapping)

        # Remove unwanted metrics
        filtered_df = df[~df["Metric"].isin(["ape_point_distance(m)", "rotation (m)"])]
        avg_errors_per_limb = filtered_df.groupby(["Limb", "Metric"])[["min", "max","mean", "rmse", "std"]].mean()
        # Replace the index values for "Limb" using `.rename()`
        # avg_errors_per_limb = avg_errors_per_limb.rename(index=limb_mapping, level=0)
        # Define the order of limbs
        limb_order = ["Head", "Pelvis", "LeftHand", "RightHand", "LeftKnee", "RightKnee"]
        # Convert "Limb" to categorical with the specified order
        avg_errors_per_limb = avg_errors_per_limb.reset_index()  # Reset index to make "Limb" a column
        avg_errors_per_limb["Limb"] = pd.Categorical(avg_errors_per_limb["Limb"], categories=limb_order, ordered=True)
        print(avg_errors_per_limb)

        # Sort the DataFrame by "Limb" order
        avg_errors_per_limb = avg_errors_per_limb.sort_values("Limb")

        # Set index back to original structure
        avg_errors_per_limb = avg_errors_per_limb.set_index(["Limb", "Metric"])

        # print(avg_errors_per_limb)
        # avg_errors_per_limb.to_csv("results/syn_summary_table.csv")
        logging.info(avg_errors_per_limb)
        print('length mean', filtered_df[["GT_length"]].mean())
        print('length std', filtered_df[["GT_length"]].std())

        filtered_df = df[df["Metric"].isin(["ape_translation (m)"])]
        print(filtered_df)

        print('failure 3m mean', filtered_df.groupby(["Limb"])[["failure_3m"]].mean())
        print('failure 3m max', filtered_df.groupby(["Limb"])[["failure_3m"]].max())
    else:
        logging.info(f"CSV file {csv_file} not found.")
        pass