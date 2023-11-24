from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from backend.train.train import Generator

from backend.train_2.train import CycleGAN
from PIL import Image
from io import BytesIO
import os
import tensorflow as tf
from fastapi.middleware.cors import CORSMiddleware
import torchvision.transforms as transforms
import base64

import torch


app = FastAPI()

# Load your Monet Generator model


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SIZE = [256, 256]
DEBUG = False
MODEL_CONFIG = {  # 模型配置設定
    # the type of generator, and the number of residual blocks if ResNet generator is used
    "gen_name": "unet",  # types: 'unet', 'resnet'
    "num_resblocks": 6,
    # the number of filters in the first layer for the generators and discriminators
    "hid_channels": 64,
    # using DeepSpeed's FusedAdam (currently GPU only) is slightly faster
    "optimizer": ds.ops.adam.FusedAdam
    if torch.cuda.is_available()
    else torch.optim.Adam,
    # the learning rate and beta parameters for the Adam optimizer
    "lr": 2e-4,
    "betas": (0.5, 0.999),
    # the weights used in the identity loss and cycle loss
    "lambda_idt": 0.5,
    "lambda_cycle": (10, 10),  # (MPM direction, PMP direction)
    # the size of the buffer that stores previously generated images
    "buffer_size": 100,
    # the number of epochs for training
    "num_epochs": 1 if not DEBUG else 2,
    # the number of epochs before starting the learning rate decay
    "decay_epochs": 18 if not DEBUG else 1,
}
# PATH = "../../monet_generator_weights/PyTorch/checkpoint4.ckpt"


class ImageData(BaseModel):
    image: str
    weights: str


class OutputImage(BaseModel):
    generated_image: str  # Change the field type to string


@app.get("/")
def index():
    return {"message": "Hello World"}


def _load_image(image_binary):
    image = tf.image.decode_image(image_binary, channels=3)
    image = (tf.cast(image, tf.float32) / 127.5) - 1

    image = tf.image.resize(image, SIZE)
    image = tf.expand_dims(image, axis=0)
    return image


def _encode_generated_image(image):
    generated_image_base64 = tf.io.encode_jpeg(
        tf.cast(image[0] * 127.5 + 127.5, tf.uint8)
    ).numpy()
    return base64.b64encode(generated_image_base64).decode("utf-8")


def _load_tf_model(weights):
    model = Generator()
    model.load_weights(weights)
    return model


@app.post("/process_image_tf", response_model=OutputImage)
async def process_tensorflow_image(image_data: ImageData):
    image_binary = base64.b64decode(image_data.image)
    model = _load_tf_model(image_data.weights)

    with Image.open(BytesIO(image_binary)) as img:
        original_size = img.size[::-1]

    image = _load_image(image_binary)
    prediction = model(image)
    resized_generated_image = tf.image.resize(prediction, original_size)
    generated_image_base64 = _encode_generated_image(resized_generated_image)
    return OutputImage(generated_image=generated_image_base64)


@app.post("/process_image_pt", response_model=OutputImage)
async def process_pytorch_image(image_data: ImageData):
    model = CycleGAN(**MODEL_CONFIG)
    model.load_state_dict(torch.load(image_data.weights)["state_dict"])
    model.eval()

    generator = model.gen_PM
    image_binary = base64.b64decode(image_data.image)

    with Image.open(BytesIO(image_binary)) as img:
        original_size = img.size[::-1]

    image = Image.open(BytesIO(image_binary)).convert("RGB")

    preprocess = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            # You might need to adjust the normalization parameters based on your model
            transforms.Resize(SIZE),  # Define SIZE according to your requirement
        ]
    )

    image = preprocess(image)
    image = torch.unsqueeze(image, 0)

    with torch.no_grad():
        prediction = model(image)

    resized_generated_image = transforms.functional.resize(prediction, original_size)
    image = (resized_generated_image[0] * 0.5 + 0.5) * 255.0  # Reverse normalization
    image = image.permute(1, 2, 0).clamp(0, 255).to(torch.uint8)
    generated_image_pil = Image.fromarray(image.cpu().numpy())
    buffered = BytesIO()
    generated_image_pil.save(buffered, format="JPEG")
    generated_image_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

    return OutputImage(generated_image=generated_image_base64)


@app.get("/weight_options")
async def get_weights():
    folder_path = "monet_generator_weights/TensorFlow"
    weight_options = []

    for filename in os.listdir(folder_path):
        if os.path.isfile(os.path.join(folder_path, filename)):
            weight_options.append(filename)

    return {"weight_options": weight_options}
