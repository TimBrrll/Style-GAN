import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import matplotlib.pyplot as plt
import numpy as np
import os

DATA_PATH = r"data"

AUTOTUNE = tf.data.experimental.AUTOTUNE

MONET_FILENAMES = tf.io.gfile.glob(str(DATA_PATH + "/monet_jpg/*.jpg"))
print("Monet JPEG Files:", len(MONET_FILENAMES))

IMAGE_FILENAMES = tf.io.gfile.glob(str(DATA_PATH + "/photo_jpg/*jpg"))
print("Normal JPEG Files:", len(IMAGE_FILENAMES))

# Env Variables
IMAGE_SIZE = [256, 256]


# normalizing the images to [-1, 1]
def decode_image(image):
    image = tf.image.decode_jpeg(image, channels=3)
    image = (tf.cast(image, tf.float32) / 127.5) - 1
    image = tf.reshape(image, [*IMAGE_SIZE, 3])
    return image


def read_tfrecord(example):
    tfrecord_format = {
        "image_name": tf.io.FixedLenFeature([], tf.string),
        "image": tf.io.FixedLenFeature([], tf.string),
        "target": tf.io.FixedLenFeature([], tf.string),
    }
    example = tf.io.parse_single_example(example, tfrecord_format)
    image = decode_image(example["image"])
    return image


def load_dataset(filenames, labelled=True, ordered=False):
    dataset = tf.data.Dataset.from_tensor_slices(filenames)
    dataset = dataset.map(lambda x: tf.io.read_file(x), num_parallel_calls=AUTOTUNE)
    dataset = dataset.map(decode_image, num_parallel_calls=AUTOTUNE)
    if not ordered:
        dataset = dataset.shuffle(1000)
    return dataset


monet_ds = load_dataset(MONET_FILENAMES, labelled=True).batch(1)
photo_ds = load_dataset(IMAGE_FILENAMES, labelled=True).batch(1)

example_monet = next(iter(monet_ds))
example_photo = next(iter(photo_ds))


plt.subplot(121)
plt.title("Photo")
plt.imshow(example_photo[0] * 0.5 + 0.5)

plt.subplot(122)
plt.title("Monet")
plt.imshow(example_monet[0] * 0.5 + 0.5)

plt.show()
