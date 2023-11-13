from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from pydantic import BaseModel
from styleGan.train.train import Generator

import uvicorn
import tensorflow as tf
import base64
import io

app = FastAPI()

# Load your Monet Generator model
monet_generator = Generator()
monet_generator.load_weights("styleGan/monet_generator_weights/generator_monet_w_00.h5")


class ImageData(BaseModel):
    image: str


class OutputImage(BaseModel):
    generated_image: bytes


@app.get("/")
def index():
    return {"message": "Hello World"}


@app.get("/{name}")
def update(name: str):
    return {"message": f"Hello {name}"}


@app.post("/process_image", response_model=OutputImage)
async def process_image(image_data: ImageData):
    # Decode base64-encoded image
    image_binary = base64.b64decode(image_data.image)
    # Convert binary data to a BytesIO object
    image_io = io.BytesIO(image_binary)

    # Decode the image using TensorFlow
    image = tf.image.decode_image(image_io.read(), channels=3)
    image = (tf.cast(image, tf.float32) / 127.5) - 1
    image = tf.image.resize(image, [256, 256])
    image = tf.expand_dims(image, axis=0)  # Add a batch dimension

    # Generate Monet-style image
    prediction = monet_generator(image)
    # You can save the prediction as an image file if needed
    # tf.keras.preprocessing.image.save_img("monet_style_image.jpg", prediction[0])

    # Convert the prediction to bytes for response
    predicted_image_base64 = base64.b64encode(
        tf.image.encode_jpeg(tf.cast(prediction[0] * 127.5 + 127.5, tf.uint8)).numpy()
    ).decode("utf-8")

    response = OutputImage(generated_image=predicted_image_base64)
    return response


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
