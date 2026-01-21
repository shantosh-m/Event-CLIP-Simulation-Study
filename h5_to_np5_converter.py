import h5py
import numpy as np

INPUT_FILE = "./events.h5"                  # Input file
OUTPUT_FILE = "event_stream.npy"            # The output file
# ----------------

def convert():
    print(f"Reading {INPUT_FILE}...")
    
    with h5py.File(INPUT_FILE, "r") as f:
        # 1. Access the 'events' container
        if 'events' not in f:
            print("CRITICAL ERROR: No 'events' key found in file.")
            return
        
        dataset = f['events']
        print(f"Found 'events' object. Shape: {dataset.shape}")

        # 2. Load Data (Handle the 'Field Name' Error)
        # We load the whole matrix into memory first
        data = dataset[:] 
        
        # v2e H5 format is typically: [Timestamp, X, Y, Polarity]
        # This corresponds to columns 0, 1, 2, 3
        print("Extracting columns by index...")
        t = data[:, 0]
        x = data[:, 1]
        y = data[:, 2]
        p = data[:, 3]

        # --- SANITY CHECK (Crucial!) ---
        # Timestamps should be huge numbers or increasing floats. 
        # X and Y should be small (0-346).
        print(f"DEBUG Check -> First T: {t[0]}, First X: {x[0]}")
        
        if np.max(x) > 1000 and np.max(t) < 1000:
            print("WARNING: It looks like T and X are swapped. Swapping them back...")
            # If X is huge and T is small, they are likely swapped. 
            # (Just a safeguard, usually v2e is correct [t,x,y,p])
            temp = t
            t = x
            x = temp

    print(f"Loaded {len(t)} events.")

    # 3. Stack and Save for Event-CLIP
    # Event-CLIP expects: [x, y, t, p] as mentioned in the paper
    print("Stacking into [x, y, t, p] format...")
    all_events = np.stack((x, y, t, p), axis=1)
    
    # Convert to Float32 (Required by the model)
    all_events = all_events.astype(np.float32)

    print(f"Saving to {OUTPUT_FILE} with shape {all_events.shape}...")
    np.save(OUTPUT_FILE, all_events)
    print("SUCCESS! conversion complete.")

if __name__ == "__main__":
    convert()

# <--------------------------------------------------------------------->
# Below code confirms that events.h5 file has Keys:events

import h5py

EVENT_FILE = "./events.h5"  # .h5 file

# Open the file
with h5py.File(EVENT_FILE, 'r') as f:
    print("Keys:", list(f.keys())) # List top-level groups/datasets
