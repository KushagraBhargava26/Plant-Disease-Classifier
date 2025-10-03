# Plant Disease Classification using Deep Learning

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10%2B-orange)
![Keras](https://img.shields.io/badge/Keras-informational)

This project uses a deep learning model to classify 38 different types of plant diseases from leaf images. The model is built using TensorFlow and Keras, employing transfer learning with the **MobileNetV2** architecture for high accuracy.



---
## 📋 Project Structure
The project is organized into a clean and reusable structure.
```
Plant-Disease-Classifier/
├── .env                  # For storing secret Kaggle API keys
├── .gitignore            # Specifies files for Git to ignore
├── plant_disease_model.keras   # The final trained model
├── predict.py            # Script to make predictions on new images
├── README.md             # This instruction file
├── requirements.txt      # List of Python dependencies
├── setup_and_download.py # Script to download the dataset from Kaggle
└── notebooks/
    └── Plant_disease_detection_model.ipynb
```
---

## 🚀 Workflow & How to Use

This project has two main phases: training the model (which is best done on a powerful machine like Google Colab) and making predictions (which can be done locally).

### Step 1: Local Setup (Done Once)
This prepares your computer to run the project.

1.  **Prerequisites:** Make sure you have Python 3.10+ and Git installed.

2.  **Clone the Repository:**
    ```bash
    git clone [https://github.com/YOUR_USERNAME/Plant-Disease-Classifier.git](https://github.com/YOUR_USERNAME/Plant-Disease-Classifier.git)
    cd Plant-Disease-Classifier
    ```

3.  **Create a Virtual Environment:**
    ```bash
    # Create the virtual environment
    python -m venv venv
    # Activate it on Windows
    .\venv\Scripts\activate
    # Or on Mac/Linux
    # source venv/bin/activate
    ```

4.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

5.  **Set Up Credentials:**
    Create a file named `.env` in the root directory. Open it and add your Kaggle API credentials. You can get these from your Kaggle account page.
    ```
    KAGGLE_USERNAME="your_kaggle_username"
    KAGGLE_KEY="your_kaggle_api_key"
    ```

### Step 2: Training the Model
Training is computationally intensive and is highly recommended to be done using a free GPU on Google Colab.

1.  **Upload to Colab:** Go to [Google Colab](https://colab.research.google.com/) and upload the `notebooks/Plant_disease_detection_model.ipynb` file.

2.  **Set Runtime:** In the Colab menu, go to `Runtime` -> `Change runtime type` and select **T4 GPU**.

3.  **Download Data in Colab:** Add a new cell at the top of the notebook and run the following code to download the dataset *into the Colab environment*:
    ```python
    import kagglehub
    import os
    path = kagglehub.dataset_download("vipoooool/new-plant-diseases-dataset")
    full_dataset_dir = os.path.join(path, 'New Plant Diseases Dataset(Augmented)', 'New Plant Diseases Dataset(Augmented)')
    ```
4.  **Train the Model:** Run all the subsequent cells in the notebook to start training.

5.  **Download the Trained Model:** Once training is complete, find the `plant_disease_model.keras` file in the Colab file browser (left panel), right-click it, and select **Download**.

6.  **Place the Model:** Move the downloaded `plant_disease_model.keras` file into the root of your local project folder.

### Step 3: Making Predictions (Locally)
Once the trained model is in your project folder, you can classify new images from your terminal.

1.  **Run the Prediction Script:**
    ```bash
    python predict.py path/to/your/image.jpg
    ```
    A window will pop up showing the image with its predicted class and the model's confidence.

---

### Alternative: Training Locally
If you have a powerful local GPU, you can also train the model on your own machine.

1.  **Run the Setup Script:**
    ```bash
    python setup_and_download.py
    ```
2.  **Configure the Notebook:** The script will print the full path where the dataset was downloaded. **Copy this path.** Open the local `notebooks/Plant_disease_detection_model.ipynb` file and paste the path into the `full_dataset_dir` variable.
    **Important**: If you're on Windows, remember to put an `r` before the string (e.g., `full_dataset_dir = r'C:\...'`).

3.  **Run the Notebook:** Execute all the cells in your local Jupyter environment to train the model. The final `plant_disease_model.keras` file will be saved in your project's root folder.

---

## 🛠️ Model Architecture
The model uses transfer learning with **MobileNetV2** (pre-trained on ImageNet) as its base. A custom classification head is added, consisting of a `GlobalAveragePooling2D` layer, a `Dropout` layer for regularization, and a final `Dense` layer with `softmax` activation for the 38 classes. The model is then fine-tuned by unfreezing the last 20 layers of the base model and training at a very low learning rate.

---

## 💻 Technologies Used
- **TensorFlow & Keras**: For building and training the deep learning model.
- **KaggleHub & Kaggle API**: For downloading the dataset.
- **NumPy & Matplotlib**: For data handling and visualization.
- **Google Colab**: For free GPU-accelerated training.