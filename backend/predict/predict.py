from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from pydantic import BaseModel
from backend.train.train import Generator

import tensorflow as tf
import base64
import io

app = FastAPI()

# Load your Monet Generator model
monet_generator = Generator()
monet_generator.load_weights("backend/monet_generator_weights/generator_monet_w_00.h5")


class ImageData(BaseModel):
    image: str


class OutputImage(BaseModel):
    generated_image: bytes


@app.get("/")
def index():
    return {"message": "Hello World"}


@app.post("/process_image", response_model=OutputImage)
async def process_image(image_data: ImageData):
    image_binary = base64.b64decode(image_data.image)
    image_io = io.BytesIO(image_binary)

    # Decode the image using TensorFlow
    image = tf.image.decode_image(image_io.read(), channels=3)
    image = (tf.cast(image, tf.float32) / 127.5) - 1
    image = tf.image.resize(image, [256, 256])
    image = tf.expand_dims(image, axis=0)  # Add a batch dimension

    # Generate Monet-style image
    prediction = monet_generator(image)

    predicted_image_base64 = base64.b64encode(
        tf.image.encode_jpeg(tf.cast(prediction[0] * 127.5 + 127.5, tf.uint8)).numpy()
    ).decode("utf-8")

    response = OutputImage(generated_image=predicted_image_base64)
    return response
