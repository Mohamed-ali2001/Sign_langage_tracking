
from model.base_model import create_lenet5

from data.load_data import load_data

# training parameters
epochs = 50
batch_size = 64

# load and preprocess data
X_train, y_train, X_test, y_test = load_data()

# create the model
model = create_lenet5(input_shape=X_train.shape[1:], num_classes=26)

# train the model
model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size,
          validation_split=0.1)

# save the trained model
model.save('saved_models/lenet5_sign_langage_mnist.keras')

print("Model saved") 