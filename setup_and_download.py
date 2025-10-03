# ==============================================================================
# FILENAME: setup_and_download.py 
#
# OVERVIEW:
# This script uses the kagglehub library to download the dataset.
# It will print the exact path where the data is stored.
# ==============================================================================

import kagglehub
import os

print("--- Starting Dataset Download with KaggleHub ---")


try:
    path = kagglehub.dataset_download("vipoooool/new-plant-diseases-dataset")
    print("\n✅ Dataset download complete!")
    print(f"\nIMPORTANT: Your dataset is located at the following path:")
    print(path)
    
    full_notebook_path = os.path.join(path, 'New Plant Diseases Dataset(Augmented)', 'New Plant Diseases Dataset(Augmented)')
    print(f"\nCOPY THIS PATH into your notebook for the 'full_dataset_dir' variable:")
    print(full_notebook_path)

except Exception as e:
    print(f"\n❌ An error occurred: {e}")
    print("Please ensure you have run 'pip install kagglehub' and your kaggle.json is set up correctly.")

print("\n--- Setup complete! ---")
