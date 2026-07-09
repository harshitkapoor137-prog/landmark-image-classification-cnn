# Loading landmark dataset from directory
# Dataset contains different folders for each landmark class
import tensorflow as tf
from tensorflow.keras import layers, models
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "/content/landmarks",
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(180,180),
    batch_size=32
)
val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "/content/landmarks",
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(180,180),
    batch_size=32
)
# Normalizing image pixel values    
normalization_layer = layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))
# Creating CNN model for multi-class classification
model = models.Sequential([
    layers.Conv2D(32, 3, activation='relu', input_shape=(180,180,3)),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    # Output layer size equals number of landmark classes
    layers.Dense(len(train_ds.class_names), activation='softmax')
])
#Compiling the model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
#Training the model
model.fit(train_ds, validation_data=val_ds, epochs=5)