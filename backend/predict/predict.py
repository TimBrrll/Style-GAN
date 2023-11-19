from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from backend.train.train import Generator
import tensorflow as tf
from fastapi.middleware.cors import CORSMiddleware
import base64

app = FastAPI()

# Load your Monet Generator model
monet_generator = Generator()
monet_generator.load_weights("backend/monet_generator_weights/generator_monet_w_01.h5")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173"
    ],  # Update this with your frontend URL in production for security
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ImageData(BaseModel):
    image: str


class OutputImage(BaseModel):
    generated_image: str  # Change the field type to string


@app.get("/")
def index():
    return {"message": "Hello World"}


@app.post("/process_image", response_model=OutputImage)
async def process_image(image_data: ImageData):
    image_binary = base64.b64decode(image_data.image)

    # Decode the image using TensorFlow
    image = tf.image.decode_image(image_binary, channels=3)
    image = (tf.cast(image, tf.float32) / 127.5) - 1
    image = tf.image.resize(image, [256, 256])
    image = tf.expand_dims(image, axis=0)  # Add a batch dimension

    # Generate Monet-style image
    prediction = monet_generator(image)

    # Encode the generated Monet-style image to base64
    generated_image_base64 = tf.io.encode_jpeg(
        tf.cast(prediction[0] * 127.5 + 127.5, tf.uint8)
    ).numpy()
    generated_image_base64 = base64.b64encode(generated_image_base64).decode("utf-8")

    return OutputImage(generated_image=generated_image_base64)
