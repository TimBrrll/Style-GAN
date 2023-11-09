from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from pydantic import BaseModel
from train import Generator

import uvicorn
import tensorflow as tf
import numpy as np

app = FastAPI()

# Load your Monet Generator model
monet_generator = Generator()
monet_generator.load_weights("styleGan/generator_monet_w_00.h5")


class ImageData(BaseModel):
    image: bytes


@app.get("/")
def index():
    return {"message": "Hello World"}


@app.get("/{name}")
def update(name: str):
    return {"message": f"Hello {name}"}


@app.post("/process_image")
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
