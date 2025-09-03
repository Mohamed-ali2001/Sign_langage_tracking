
import cv2
import time
import numpy as np
# import mediapipe for hand tracking
import mediapipe as mp
import tensorflow as tf
# import deque for efficient queue operations
from collections import deque

# Load the trained model for sign language recognition
model = tf.keras.models.load_model('saved_models/lenet5_sign_langage_mnist.keras')


# HandDetector class for detecting and tracking hands
class HandDetector:
    def __init__(self, mode=False, maxHands=1, detectionCon=0.7, trackCon=0.7):
        self.mode = bool(mode)  # static image mode or video stream
        self.maxHands = int(maxHands)  # max number of hands to detect
        self.detectionCon = float(detectionCon)  # detection confidence
        self.trackCon = float(trackCon)  # tracking confidence

        # setup mediapipe hands solution
        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxHands,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon
        )
        self.mpDraw = mp.solutions.drawing_utils  # drawing utilities
        self.results = None  # store results

    # find hands in the image and optionally draw landmarks
    def findHands(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # convert to RGB
        self.results = self.hands.process(imgRGB)

        if self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(img, handLms, self.mpHands.HAND_CONNECTIONS)

        return img

    def findPosition(self, img, handNo=0, draw=True):
        lmList = []
        if self.results and self.results.multi_hand_landmarks:
            try:
                myHand = self.results.multi_hand_landmarks[handNo]
                for id, lm in enumerate(myHand.landmark):
                    h, w, c = img.shape
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lmList.append([id, cx, cy])
                    if draw:
                        cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)
            except IndexError:
                pass
        return lmList


def extract_hand_roi(img, lmList, padding=40):
    if len(lmList) == 0:
        return None

    x_vals = [pt[1] for pt in lmList]
    y_vals = [pt[2] for pt in lmList]
    x_min, x_max = max(min(x_vals) - padding, 0), min(max(x_vals) + padding, img.shape[1])
    y_min, y_max = max(min(y_vals) - padding, 0), min(max(y_vals) + padding, img.shape[0])

    roi = img[y_min:y_max, x_min:x_max]
    if roi.size == 0:
        return None

    # Convert to grayscale
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Invert the image (white hand on black background)
    roi_inverted = cv2.bitwise_not(roi_gray)

    # Resize to 28x28
    roi_resized = cv2.resize(roi_inverted, (28, 28), interpolation=cv2.INTER_AREA)

    return roi_resized


def preprocess_roi(roi):
    roi = roi.astype("float32") / 255.0
    roi = roi.reshape(1, 28, 28, 1)
    return roi


def main():
    cap = cv2.VideoCapture(0)
    detector = HandDetector()
    pTime = 0
    detected_word = ""
    cooldown_counter = 0
    prediction_buffer = deque(maxlen=5)
    last_letter = ""

    while True:
        success, img = cap.read()
        if not success:
            break

        img = detector.findHands(img)
        lmList = detector.findPosition(img, draw=False)

        roi = extract_hand_roi(img, lmList)
        predicted_letter = ""

        if roi is not None:
            cv2.imshow("ROI", roi)

            processed_roi = preprocess_roi(roi)
            prediction = model.predict(processed_roi, verbose=0)
            predicted_class = np.argmax(prediction)

            # prediction using moving mode
            prediction_buffer.append(predicted_class)
            most_common_class = max(set(prediction_buffer), key=prediction_buffer.count)
            predicted_letter = chr(most_common_class + 65)  # A = 0 → chr(65) = 'A'

            
            if cooldown_counter == 0 and predicted_letter != last_letter:
                detected_word += predicted_letter
                last_letter = predicted_letter
                cooldown_counter = 15  

        if cooldown_counter > 0:
            cooldown_counter -= 1

        
        if predicted_letter:
            cv2.putText(img, f'Letter: {predicted_letter}', (10, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

        # Display the full detected word
        cv2.putText(img, f'Word: {detected_word}', (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 3)

        # Show FPS
        cTime = time.time()
        fps = 1 / (cTime - pTime + 1e-6)
        pTime = cTime
        cv2.putText(img, f'FPS: {int(fps)}', (10, 50),
                    cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 255), 2)

        cv2.imshow("Sign Language Live Detection", img)

        key = cv2.waitKey(1)
        if key == ord('q'):
            break
        elif key == ord('c'):  # Press 'c' to clear the word
            detected_word = ""
            last_letter = ""
            prediction_buffer.clear()
            cooldown_counter = 0

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
