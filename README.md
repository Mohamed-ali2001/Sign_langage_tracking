# Sign Language Recognition Project

## Overview
This project aims to recognize American Sign Language (ASL) letters using deep learning and computer vision. It consists of two main components:
- A Convolutional Neural Network (CNN) model trained on the Sign Language MNIST dataset imported from kaggle
- A real-time hand tracking and prediction module using your webcam.

## Project Structure
```
├── data/
│   ├── load_data.py
│   ├── sign_mnist_train.csv
│   ├── sign_mnist_test.csv
├── experiment/
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── handtracking.py
├── model/
│   ├── base_model.py
├── saved_models/
│   ├── lenet5_sign_langage_mnist.keras
```

## Data Choice
- **Dataset:** [Sign Language MNIST](https://www.kaggle.com/datasets/datamunge/sign-language-mnist)
- **Reason:** It provides labeled images of hand signs for each ASL letter.
- **Files:**
  - `sign_mnist_train.csv`: Training data
  - `sign_mnist_test.csv`: Test data

## Model: LeNet-5 CNN
- **Defined in:** `model/base_model.py`
- **Architecture:**
  - Two convolutional layers with average pooling
  - Two dense layers
  - Output layer with softmax activation for 26 classes
  this a lenet5 model well known model used for the standard mnist dataset
- **Training:**
  - See `experiment/train_model.py`
  - Uses categorical crossentropy loss and Adam optimizer
  - Trained for 50 epochs with batch size 64
- **Evaluation:**
  - See `experiment/evaluate_model.py`
  - Prints test accuracy (85%)

## Hand Tracking Module
- **File:** `experiment/handtracking.py`
- **Inspiration:** This module is inspired by Murtaza Hassan's tutorials on YouTube ([Murtaza's Workshop - Robotics and AI](https://www.youtube.com/c/MurtazasWorkshopRoboticsandAI)).
- **Libraries Used:**
  - OpenCV: For video capture and image processing
  - MediaPipe: For hand landmark detection
  - TensorFlow: For loading the trained model and making predictions
- **Key Functions:**
  - `HandDetector`: Detects and tracks hands using MediaPipe
  - `findHands`: Finds hands in the video frame and draws landmarks
  - `findPosition`: Gets the position of hand landmarks
  - Preprocessing: Extracts the region of interest, resizes, and normalizes it for the CNN model and according to the data used for training
  - Prediction: Uses the CNN to predict the letter shown

## Limitations
- **Model Accuracy:** The CNN achieves high accuracy on the test set.
- **Real-World Performance:** The hand tracking module may struggle to distinguish between certain letters when using your own hands. This is due to:
  - Differences between the dataset images and real webcam input to some extent
  - Variability in hand shapes, lighting, and camera angles
  - Some ASL letters are visually similar and hard to separate

## How to Run
### 1. Setup Environment
- Create a Python virtual environment:
  ```powershell
  python -m venv venv
  .\venv\Scripts\Activate
  ```
- Install required packages from `requirements.txt`:
  ```powershell
  pip install -r requirements.txt
  ```

### 2. Train the Model (Optional)
- Run the training script:
  ```powershell
  python experiment/train_model.py
  ```
- The trained model will be saved in `saved_models/lenet5_sign_langage_mnist.keras`

### 3. Evaluate the Model
You can modify the structure of the model in `model/base_model.py` to test other alternatives and improve accuracy
- Re run the evaluation script:
  ```powershell
  python experiment/evaluate_model.py
  ```

### 4. Run Hand Tracking Demo
- Start the hand tracking module:
  ```powershell
  python experiment/handtracking.py
  ```
- Show a sign language letter to your webcam and see the predicted result.

## Credits
- Hand tracking code inspired by Murtaza Hassan's YouTube tutorials.
- Dataset: Sign Language MNIST from Kaggle.

## Notes
- For best results, use a plain background and good lighting.
- Some letters may be difficult to distinguish due to limitations in the dataset and real-time hand tracking.

