
# Program 1
Follow the instruction below and then report how the performance changed. (apply all at once)
•	Convolutional input layer, 32 feature maps with a size of 3×3 and a rectifier activation function.
•	Dropout layer at 20%.
•	Convolutional layer, 32 feature maps with a size of 3×3 and a rectifier activation function.
•	Max Pool layer with size 2×2.
•	Convolutional layer, 64 feature maps with a size of 3×3 and a rectifier activation function.
•	Dropout layer at 20%.
•	Convolutional layer, 64 feature maps with a size of 3×3 and a rectifier activation function.
•	Max Pool layer with size 2×2.
•	Convolutional layer, 128 feature maps with a size of 3×3 and a rectifier activation function.
•	Dropout layer at 20%.
•	Convolutional layer,128 feature maps with a size of 3×3 and a rectifier activation function.
•	Max Pool layer with size 2×2.
•	Flatten layer.
•	Dropout layer at 20%.
•	Fully connected layer with 1024 units and a rectifier activation function.
•	Dropout layer at 20%.
•	Fully connected layer with 512 units and a rectifier activation function.
•	Dropout layer at 20%.
•	Fully connected output layer with 10 units and a Softmax activation function

# Program Description:

1. The source code has been provided for cifar10 dataset consisting of images. 
2. The objective is to create a CNN model for the purpose of creating a model to predict the images in a given dataset. 
3. First we import the libraries required to load and read the dataset.
4. This is followed by splitting the dataset into training and testing part.
5. Training will be done on 50000 samples and testing will be done on 10000 samples.
6. The model used is sequential after creating the sequential model we apply the CNN model while using convolutional layers, giving a kernel size and input shape.
7. The dropout rate and the maxpooling parameters are applied in the model and the activation function used is relu.
8. The activation function used in the outer layer is softmax.
9. After creating the model we train the model using model.fit and then check the accuracy of the model. 
10. It has 25 epochs and the batch size is 128. Since it has a lot of epochs it needs more time for execution. 
11. The accuracy for the program is 76.73%

# Program/ Source Code:

# Simple CNN model for CIFAR-10
import numpy
from keras.datasets import cifar10
from keras.models import Sequential
from keras.layers import Dense, BatchNormalization
from keras.layers import Dropout
from keras.layers import Flatten
from keras.constraints import maxnorm
from keras.optimizers import SGD
from keras.layers.convolutional import Conv2D
from keras.layers.convolutional import MaxPooling2D
from keras.utils import np_utils
from keras import backend as k
import tensorflow as tf
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings

tf.keras.backend.image_data_format()

# fix random seed for reproducibility
seed = 7
numpy.random.seed(seed)
# load data
(X_train, y_train), (X_test, y_test) = cifar10.load_data()
# normalize inputs from 0-255 to 0.0-1.0
X_train = X_train.astype('float32')
X_test = X_test.astype('float32')
X_train = X_train / 255.0
X_test = X_test / 255.0
# one hot encode outputs
y_train = np_utils.to_categorical(y_train)
y_test = np_utils.to_categorical(y_test)
num_classes = y_test.shape[1]



# Create the model
model = Sequential()

model.add(Conv2D(32, padding= 'same', kernel_size=3,activation='relu',input_shape=(32,32,3),kernel_constraint=maxnorm(3)))

model.add(Dropout(0.2))
model.add(Conv2D(32,padding= 'same', kernel_size=3,activation='relu',input_shape=(32,32,3), kernel_constraint=maxnorm(3)))

model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Conv2D(64,kernel_size=3,padding='same',activation='relu', kernel_constraint=maxnorm(3)))

model.add(Dropout(0.2))

model.add(Conv2D(64,kernel_size=3,padding= 'same',activation='relu', kernel_constraint=maxnorm(3)))

model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Conv2D(128,kernel_size=3,padding= 'same' , activation='relu', kernel_constraint=maxnorm(3)))

model.add(Dropout(0.2))
model.add(Conv2D(128,kernel_size=5,padding='same',activation='relu', kernel_constraint=maxnorm(3)))

model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Flatten())
model.add(Dropout(0.2))
model.add(Dense(512, activation='relu', kernel_constraint=maxnorm(3)))

model.add(Dropout(0.2))
model.add(Dense(10, activation='softmax'))

# Compile model
epochs = 25
lrate = 0.01
decay = lrate/epochs
sgd = SGD(lr=lrate, momentum=0.9, decay=decay, nesterov=False)
model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])
print(model.summary())
# Fit the model
history = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=epochs, batch_size=128)
# Final evaluation of the model
scores = model.evaluate(X_test, y_test, verbose=0)
print("Accuracy: %.2f%%" % (scores[1]*100))
model.save('./model' + '.h5')
history_dict = history.history
history_dict.keys()

# Output:

47744/50000 [===========================>..] - ETA: 7s - loss: 0.4264 - accuracy: 0.8485
47872/50000 [===========================>..] - ETA: 6s - loss: 0.4267 - accuracy: 0.8484
48000/50000 [===========================>..] - ETA: 6s - loss: 0.4269 - accuracy: 0.8484
48128/50000 [===========================>..] - ETA: 5s - loss: 0.4270 - accuracy: 0.8484
48256/50000 [===========================>..] - ETA: 5s - loss: 0.4271 - accuracy: 0.8483
48384/50000 [============================>.] - ETA: 5s - loss: 0.4271 - accuracy: 0.8484
48512/50000 [============================>.] - ETA: 4s - loss: 0.4271 - accuracy: 0.8483
48640/50000 [============================>.] - ETA: 4s - loss: 0.4269 - accuracy: 0.8484
48768/50000 [============================>.] - ETA: 3s - loss: 0.4271 - accuracy: 0.8483
48896/50000 [============================>.] - ETA: 3s - loss: 0.4270 - accuracy: 0.8483
49024/50000 [============================>.] - ETA: 3s - loss: 0.4266 - accuracy: 0.8484
49152/50000 [============================>.] - ETA: 2s - loss: 0.4265 - accuracy: 0.8485
49280/50000 [============================>.] - ETA: 2s - loss: 0.4265 - accuracy: 0.8485
49408/50000 [============================>.] - ETA: 1s - loss: 0.4263 - accuracy: 0.8486
49536/50000 [============================>.] - ETA: 1s - loss: 0.4260 - accuracy: 0.8487
49664/50000 [============================>.] - ETA: 1s - loss: 0.4256 - accuracy: 0.8489
49792/50000 [============================>.] - ETA: 0s - loss: 0.4258 - accuracy: 0.8488
49920/50000 [============================>.] - ETA: 0s - loss: 0.4258 - accuracy: 0.8489
50000/50000 [==============================] - 162s 3ms/step - loss: 0.4257 - accuracy: 0.8489 - val_loss: 0.6935 - val_accuracy: 0.7673
Accuracy: 76.73%



Answer: The performance changed in terms of accuracy since adding more convolutional layers increases efficiency.


# Program 2:

2. predict the first 4 image of the test data. Then, print the actual label for those 4 images (label means the probability associated with them) to check if the model predicted correctly or not


# Program Description:

1. After creating the model, we predict the four images from the dataset using the model. 
2. We using the predict function to predict the images and providing the index randomly to check whether the actual label and predicted label match or not.
3. We can see after the program is executed the predicted and actual label matches each other suggesting the efficiency of the model.
4. The prediction is as shown below.

# Program/ Source Code:


img_idx = 177
plt.imshow(X_test[img_idx],aspect='auto')
plt.show()
print('Actual label:',[np.argmax(y_test[img_idx])])
# Prepare the image to predict
test_image =np.expand_dims(X_test[img_idx], axis=0)
print('Input image shape:',test_image.shape)
print('Predict Label:',[model.predict_classes(test_image,batch_size=1)[0]])
print('\nPredict Probability:\n', model.predict_proba(test_image,batch_size=1))
img_idx = 187
plt.imshow(X_test[img_idx],aspect='auto')
plt.show()
print('Actual label:',[np.argmax(y_test[img_idx])])
# Prepare the image to predict
test_image =np.expand_dims(X_test[img_idx], axis=0)
print('Input image shape:',test_image.shape)
print('Predict Label:',[model.predict_classes(test_image,batch_size=1)[0]])
print('\nPredict Probability:\n', model.predict_proba(test_image,batch_size=1))
img_idx = 197
plt.imshow(X_test[img_idx],aspect='auto')
plt.show()
print('Actual label:',[np.argmax(y_test[img_idx])])
# Prepare the image to predict
test_image =np.expand_dims(X_test[img_idx], axis=0)
print('Input image shape:',test_image.shape)
print('Predict Label:',[model.predict_classes(test_image,batch_size=1)[0]])
print('\nPredict Probability:\n', model.predict_proba(test_image,batch_size=1))
img_idx = 179
plt.imshow(X_test[img_idx],aspect='auto')
plt.show()
print('Actual label:',[np.argmax(y_test[img_idx])])
# Prepare the image to predict
test_image =np.expand_dims(X_test[img_idx], axis=0)
print('Input image shape:',test_image.shape)
print('Predict Label:',[model.predict_classes(test_image,batch_size=1)[0]])
print('\nPredict Probability:\n', model.predict_proba(test_image,batch_size=1))

# Output:

 9952/10000 [============================>.] - ETA: 0s
10000/10000 [==============================] - 5s 497us/step
Test loss: 0.6934703412055969
Test Accuracy: 76.73%
Actual label: [7]
Input image shape: (1, 32, 32, 3)
Predict Label: [7]

Predict Probability:
 [[1.6873189e-03 5.2114478e-07 3.9219931e-03 9.6316094e-04 3.7139062e-02
  7.5596417e-03 2.0357735e-04 9.4827878e-01 6.5325696e-07 2.4521950e-04]]
Actual label: [7]
Input image shape: (1, 32, 32, 3)
Predict Label: [7]

Predict Probability:
 [[1.6873189e-03 5.2114478e-07 3.9219931e-03 9.6316094e-04 3.7139062e-02
  7.5596417e-03 2.0357735e-04 9.4827878e-01 6.5325696e-07 2.4521950e-04]]
Actual label: [3]
Input image shape: (1, 32, 32, 3)
Predict Label: [2]

Predict Probability:
 [[5.83919790e-03 7.91557686e-05 5.26446044e-01 4.17497754e-01
  6.63339579e-03 4.47200285e-03 3.86195928e-02 1.01697166e-04
  2.17545457e-04 9.37894656e-05]]
Actual label: [8]
Input image shape: (1, 32, 32, 3)
Predict Label: [8]

Predict Probability:
 [[3.41508770e-03 1.28120146e-05 6.29725284e-04 1.28751877e-03
  6.29204209e-04 7.06214225e-04 2.15533364e-05 1.17769574e-04
  9.92763102e-01 4.16997354e-04]]
Actual label: [0]
Input image shape: (1, 32, 32, 3)
Predict Label: [0]

Predict Probability:
 [[7.2571754e-01 4.7087076e-04 5.8681145e-04 1.7527109e-05 7.5149983e-05
  4.3095429e-06 8.1014085e-05 2.8780432e-04 1.1416267e-03 2.7161735e-01]]

Process finished with exit code 0


# Program 3:

Visualize Loss and Accuracy using the history object

# Program Description:

1.  The source code has been provided for cifar10 dataset consisting of images. 
2. The objective is to create a CNN model for the purpose of creating a model to predict the images in a given dataset. 
3. First we import the libraries required to load and read the dataset.
4. This is followed by splitting the dataset into training and testing part.
5. Training will be done on 50000 samples and testing will be done on 10000 samples.
6. The model used is sequential after creating the sequential model we apply the CNN model while using convolutional layers, giving a kernel size and input shape.
7. The dropout rate and the maxpooling parameters are applied in the model and the activation function used is relu.
8. The activation function used in the outer layer is softmax.
9. After creating the model we train the model using model.fit and then check the accuracy of the model. 
10. It has 25 epochs and the batch size is 128. Since it has a lot of epochs it needs more time for execution. 
11. The accuracy for the program is 76.73%In the third part of the program we plot the validation loss and accuracy plots as opposed to the number of epochs.
12. It can be observed from the graphs that as the number of epochs keeps on increasing the accuracy keeps on increasing and the loss quotient keeps on decreasing.
13. For plotting graphs, we use the history object.
14. The plots are saved in the screenshot folder.

# Program/ Source Code:

# Simple CNN model for CIFAR-10
import numpy
from keras.datasets import cifar10
from keras.models import Sequential
from keras.layers import Dense, BatchNormalization
from keras.layers import Dropout
from keras.layers import Flatten
from keras.constraints import maxnorm
from keras.optimizers import SGD
from keras.layers.convolutional import Conv2D
from keras.layers.convolutional import MaxPooling2D
from keras.utils import np_utils
from keras import backend as k
import tensorflow as tf
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings

tf.keras.backend.image_data_format()

# fix random seed for reproducibility
seed = 7
numpy.random.seed(seed)
# load data
(X_train, y_train), (X_test, y_test) = cifar10.load_data()
# normalize inputs from 0-255 to 0.0-1.0
X_train = X_train.astype('float32')
X_test = X_test.astype('float32')
X_train = X_train / 255.0
X_test = X_test / 255.0
# one hot encode outputs
y_train = np_utils.to_categorical(y_train)
y_test = np_utils.to_categorical(y_test)
num_classes = y_test.shape[1]



# Create the model
model = Sequential()

model.add(Conv2D(32, padding= 'same', kernel_size=3,activation='relu',input_shape=(32,32,3),kernel_constraint=maxnorm(3)))

model.add(Dropout(0.2))
model.add(Conv2D(32,padding= 'same', kernel_size=3,activation='relu',input_shape=(32,32,3), kernel_constraint=maxnorm(3)))

model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Conv2D(64,kernel_size=3,padding='same',activation='relu', kernel_constraint=maxnorm(3)))

model.add(Dropout(0.2))

model.add(Conv2D(64,kernel_size=3,padding= 'same',activation='relu', kernel_constraint=maxnorm(3)))

model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Conv2D(128,kernel_size=3,padding= 'same' , activation='relu', kernel_constraint=maxnorm(3)))

model.add(Dropout(0.2))
model.add(Conv2D(128,kernel_size=5,padding='same',activation='relu', kernel_constraint=maxnorm(3)))

model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Flatten())
model.add(Dropout(0.2))
model.add(Dense(512, activation='relu', kernel_constraint=maxnorm(3)))

model.add(Dropout(0.2))
model.add(Dense(10, activation='softmax'))

# Compile model
epochs = 25
lrate = 0.01
decay = lrate/epochs
sgd = SGD(lr=lrate, momentum=0.9, decay=decay, nesterov=False)
model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])
print(model.summary())
# Fit the model
history = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=epochs, batch_size=128)
# Final evaluation of the model
scores = model.evaluate(X_test, y_test, verbose=0)
print("Accuracy: %.2f%%" % (scores[1]*100))
model.save('./model' + '.h5')
history_dict = history.history
history_dict.keys()

# VALIDATION LOSS curves

plt.clf()
history_dict = history.history
loss_values = history_dict['loss']
val_loss_values = history_dict['val_loss']
epochs = range(1, (len(history_dict['loss']) + 1))
plt.plot(epochs, loss_values, 'bo', label='Training loss')
plt.plot(epochs, val_loss_values, 'b', label='Validation loss')
plt.title('Training and validation loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()

# VALIDATION ACCURACY curves

plt.clf()
acc_values = history_dict['accuracy']
val_acc_values = history_dict['val_accuracy']
epochs = range(1, (len(history_dict['accuracy']) + 1))
plt.plot(epochs, acc_values, 'bo', label='Training accuracy')
plt.plot(epochs, val_acc_values, 'b', label='Validation accuracy')
plt.title('Training and validation accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()
scores = model.evaluate(X_test, y_test, verbose=1)
print('Test loss:', scores[0])
print("Test Accuracy: %.2f%%" % (scores[1]*100))

# Output:

The graphs have been attached in the screenshot folder

