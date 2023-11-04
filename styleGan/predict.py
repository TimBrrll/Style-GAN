from tensorflow import keras
import tensorflow as tf
from train import Generator
import numpy as np
import matplotlib.pyplot as plt
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
import uvicorn


app = APIRouter()

monet_generator = Generator()
monet_generator.load_weights("generator_monet_w_00.h5")


class ImageData(BaseModel):
    image: bytes


@app.post("/process_image/")
async def process_image(image_data: ImageData):
    # Decode the uploaded image
    image = tf.image.decode_image(image_data.image, channels=3)
    image = (tf.cast(image, tf.float32) / 127.5) - 1
    image = tf.image.resize(image, [256, 256])
    image = tf.expand_dims(image, axis=0)  # Add a batch dimension

    # Generate Monet-style image
    prediction = monet_generator(image)

    # You can save the prediction as an image file if needed
    # tf.keras.preprocessing.image.save_img("monet_style_image.jpg", prediction[0])

    # Convert the prediction to bytes for response
    prediction_bytes = tf.image.encode_jpeg(
        tf.cast(prediction[0] * 127.5 + 127.5, tf.uint8)
    )

    return {"prediction": prediction_bytes}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)


# def predict(image):
#     image = tf.expand_dims(image, axis=0)  # Add a batch dimension
#     prediction = monet_generator(image)

#     plt.subplot(1, 2, 1)
#     plt.title("Original Photo")
#     plt.imshow(image[0] * 0.5 + 0.5)

#     plt.subplot(1, 2, 2)
#     plt.title("Monet-esque Photo")
#     plt.imshow(prediction[0] * 0.5 + 0.5)
#     plt.show()


# def decode_image(image):
#     IMAGE_SIZE = [256, 256]
#     image = tf.io.read_file(image_path)
#     image = tf.image.decode_jpeg(image, channels=3)
#     image = (tf.cast(image, tf.float32) / 127.5) - 1
#     image = tf.reshape(image, [*IMAGE_SIZE, 3])
#     return image


# image_path = "data/photo_jpg/ff9e94857b.jpg"
# decoded_image = decode_image(image_path)
# predict(decoded_image)
