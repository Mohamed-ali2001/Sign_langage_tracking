
import tensorflow as tf
from tensorflow.keras import layers, models

# builds a LeNet-5 style CNN for sign language classification
def create_lenet5(input_shape=(28, 28, 1), num_classes=26):
    
    model = models.Sequential([
        layers.Conv2D(6, kernel_size=(5, 5), activation='relu', input_shape=input_shape),  
        layers.AveragePooling2D(pool_size=(2, 2)),  
        layers.Conv2D(16, kernel_size=(5, 5), activation='relu'),  
        layers.AveragePooling2D(pool_size=(2, 2)), 
        layers.Flatten(), 
        layers.Dense(120, activation='relu'),  
        layers.Dense(84, activation='relu'),   
        layers.Dense(num_classes, activation='softmax')  
    ])
    
    # compile the model
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    return model  
