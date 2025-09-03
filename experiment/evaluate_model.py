
import tensorflow as tf

from data.load_data import load_data

# load test data
_,_,x_test, y_test = load_data()
# load trained model
model = tf.keras.models.load_model('saved_models/lenet5_sign_langage_mnist.keras')

# evaluate model on test data
loss, acc = model.evaluate(x_test,y_test)
print('accuracy du model est ', acc)  # print accuracy
