
import tensorflow as tf  
from tensorflow.keras.utils import to_categorical  
import pandas as pd 
import numpy as np   
from sklearn.model_selection import train_test_split  

# loads and preprocesses the sign language MNIST data

def load_data(train_path='data/sign_mnist_train.csv', test_path='data/sign_mnist_test.csv'):
    train_df = pd.read_csv(train_path,sep=',')  
    test_df = pd.read_csv(test_path, sep=',')   

    X_train = train_df.drop('label', axis=1).values  # features for training
    y_train = train_df['label'].values               # labels for training
    X_test = test_df.drop('label', axis=1).values    # features for testing
    y_test = test_df['label'].values                 # labels for testing

    X_train = X_train / 255.0  # normalize pixel values
    X_test = X_test / 255.0

    X_train = X_train.reshape(-1, 28, 28, 1)  # reshape for CNN
    X_test = X_test.reshape(-1, 28, 28, 1)

    y_train = to_categorical(y_train, num_classes=26)  # one-hot encode labels
    y_test = to_categorical(y_test, num_classes=26)

    return X_train, y_train, X_test, y_test 
