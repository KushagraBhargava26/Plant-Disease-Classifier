# ==============================================================================
# FILENAME: predict.py
# USAGE: python predict.py path/to/your/image.jpg
# ==============================================================================

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os

model_path = 'plant_disease_model.keras'
if not os.path.exists(model_path):
    print(f"ERROR: Model file not found at '{model_path}'")
    exit()

print("Loading trained model...")
model = tf.keras.models.load_model(model_path)
print("✅ Model loaded successfully.")

class_names = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight',
    'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy',
    'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

def predict_image(model, image_path, class_names_list):
    img_size = (224, 224)
    img = tf.keras.utils.load_img(image_path, target_size=img_size)
    img_array = tf.keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)

    predictions = model.predict(img_array)
    score = predictions[0]

    predicted_class = class_names_list[np.argmax(score)]
    confidence = 100 * np.max(score)

    plt.figure(figsize=(6, 6))
    display_img = tf.keras.utils.load_img(image_path)
    plt.imshow(display_img)
    plt.title(f"Prediction: {predicted_class}\nConfidence: {confidence:.2f}%")
    plt.axis("off")
    plt.show()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Classify a plant leaf image.")
    parser.add_argument("image_path", type=str, help="The path to the image file.")
    args = parser.parse_args()

    if not os.path.exists(args.image_path):
        print(f"ERROR: Image file not found at '{args.image_path}'")
    else:
        print(f"\n--- Predicting for image: {args.image_path} ---")
        predict_image(model, args.image_path, class_names)