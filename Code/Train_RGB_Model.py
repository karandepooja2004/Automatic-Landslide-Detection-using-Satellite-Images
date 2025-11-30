#Import required Libraries
# ==============================
import os
import h5py
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Conv2DTranspose, concatenate, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint

# Paths
# ============================================================
train_img_dir = "./Dataset/TrainData/img"
train_mask_dir = "./Dataset/TrainData/mask"
val_img_dir   = "./Dataset/ValidData/img"

IMG_SIZE = 128
MODEL_PATH = "Landslide_UNet_RGB_Model.h5"

# Load .h5 Images and Convert to RGB (First 3 Bands)
# ============================================================
def load_h5_images(folder_path, is_mask=False):
    images = []
    for filename in os.listdir(folder_path):
        if filename.endswith(".h5"):
            with h5py.File(os.path.join(folder_path, filename), 'r') as f:
                key = list(f.keys())[0]
                img = np.array(f[key])

            # MASK HANDLING
            if is_mask:
                if img.ndim == 1:
                    size = int(np.sqrt(img.shape[0]))
                    img = img.reshape(size, size)

                if img.ndim == 2:
                    img = np.expand_dims(img, axis=-1)

                img = img.astype(np.float32)
                img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE)).numpy()
                img = (img > 0.5).astype(np.float32)

            else:
                # IMAGE HANDLING
                if img.ndim == 3:
                    # Convert 14-channel → 3-channel RGB
                    if img.shape[-1] == 14:
                        img = img[..., :3]   # take first 3 bands

                elif img.ndim == 2:
                    img = np.stack([img, img, img], axis=-1)

                img = img.astype(np.float32)
                img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE)).numpy()
                img = img / 255.0

            images.append(img)

    return np.array(images)


# Load Dataset
# ============================================================
print("Loading Training Images...")
X_train = load_h5_images(train_img_dir, is_mask=False)

print("Loading Training Masks...")
Y_train = load_h5_images(train_mask_dir, is_mask=True)

print("Loading Validation Images...")
X_val = load_h5_images(val_img_dir, is_mask=False)

print("Training Images:", X_train.shape)
print("Training Masks :", Y_train.shape)
print("Validation Images:", X_val.shape)

# U-Net Model (Input = 128×128×3)
# ============================================================
def unet_model(input_size=(IMG_SIZE, IMG_SIZE, 3)):
    inputs = Input(input_size)

    # Encoder
    c1 = Conv2D(16, 3, activation='relu', padding='same')(inputs)
    c1 = Conv2D(16, 3, activation='relu', padding='same')(c1)
    p1 = MaxPooling2D(2)(c1)

    c2 = Conv2D(32, 3, activation='relu', padding='same')(p1)
    c2 = Conv2D(32, 3, activation='relu', padding='same')(c2)
    p2 = MaxPooling2D(2)(c2)

    # Bottleneck
    c3 = Conv2D(64, 3, activation='relu', padding='same')(p2)
    c3 = Conv2D(64, 3, activation='relu', padding='same')(c3)

    # Decoder
    u4 = Conv2DTranspose(32, 2, strides=2, padding='same')(c3)
    u4 = concatenate([u4, c2])
    c4 = Conv2D(32, 3, activation='relu', padding='same')(u4)
    c4 = Conv2D(32, 3, activation='relu', padding='same')(c4)

    u5 = Conv2DTranspose(16, 2, strides=2, padding='same')(c4)
    u5 = concatenate([u5, c1])
    c5 = Conv2D(16, 3, activation='relu', padding='same')(u5)
    c5 = Conv2D(16, 3, activation='relu', padding='same')(c5)

    outputs = Conv2D(1, 1, activation='sigmoid')(c5)

    return Model(inputs, outputs)

# Compile Model
# ============================================================
model = unet_model()
model.compile(optimizer=Adam(1e-4), loss="binary_crossentropy", metrics=["accuracy"])
model.summary()

# Train Model
# ============================================================
checkpoint = ModelCheckpoint(MODEL_PATH, save_best_only=True, verbose=1)

history = model.fit(
    X_train, Y_train,
    validation_split=0.1,
    epochs=20,
    batch_size=8,
    callbacks=[checkpoint]
)

print("Training Completed!")
print("Model Saved as:", MODEL_PATH)
