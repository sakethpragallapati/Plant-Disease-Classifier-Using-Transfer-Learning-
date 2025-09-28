import tensorflow as tf
from tensorflow import keras
import numpy as np
import os
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model

model = load_model(
    "plant_disease_model_finetuned.h5",
    custom_objects={"preprocess_input": preprocess_input}
)

img_size = (224, 224)

class_names = [
    'Bell Pepper - Bacterial Spot',
    'Bell Pepper - Healthy', 
    'Potato - Early Blight',
    'Potato - Late Blight',
    'Potato - Healthy',
    'Tomato - Bacterial Spot',
    'Tomato - Early Blight', 
    'Tomato - Late Blight',
    'Tomato - Leaf Mold',
    'Tomato - Septoria Leaf Spot',
    'Tomato - Spider Mites',
    'Tomato - Target Spot',
    'Tomato - Yellow Leaf Curl Virus',
    'Tomato - Mosaic Virus',
    'Tomato - Healthy'
]

def predict(img_path, show_top_n=5):

    if not os.path.exists(img_path):
        print(f"Error: Image file '{img_path}' not found!")
        return None, 0
    
    print(f"\n===== Analyzing Image: {img_path} =====")
    
    try:
        img = image.load_img(img_path, target_size=img_size)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)  # (1,224,224,3)
    except Exception as e:
        print(f"Error loading image: {e}")
        return None, 0

    preds = model.predict(img_array, verbose=0)
    
    # Top predictions
    top_n_idx = np.argsort(preds[0])[-show_top_n:][::-1]
    top_n_probs = preds[0][top_n_idx]
    top_n_classes = [class_names[i] for i in top_n_idx]
    
    # Print results
    print(f"\n🔍 PREDICTION RESULTS")
    print(f"{'='*50}")
    print(f"Top Prediction: {top_n_classes[0]}")
    print(f"Confidence: {top_n_probs[0]*100:.2f}%")
    print("")

    print("Other possibilities:")
    for i in range(1, min(4, len(top_n_classes))):
       rounded_confidence = round(top_n_probs[i]*100, 2)
       if rounded_confidence > 0:
           print(f"{i}. {top_n_classes[i]} - {top_n_probs[i]*100:.2f}%")
    print("")


def predict_batch(image_folder):
    image_files = [f for f in os.listdir(image_folder) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    results = []
    for img_file in image_files:
        img_path = os.path.join(image_folder, img_file)
        predicted_class, confidence = predict(img_path)
        results.append({
            'file': img_file,
            'prediction': predicted_class,
            'confidence': confidence
        })
    
    return results

if __name__ == "__main__":
    img_path = "image/tomatoD.jpeg"
    predict(img_path)