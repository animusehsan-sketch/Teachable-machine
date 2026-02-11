# Teachable-machine
supervised learning
This model (ID: `Y_IvVKWMA`) is a **Teachable Machine Image Classification** model. Based on the model's live output, it is designed to recognize and classify different types of **Waste/Recycling Materials**.

Below is a professional `README.md` file you can use for your GitHub repository.

---

# Waste Classification AI (Teachable Machine)

This repository contains a machine learning model trained using [Google Teachable Machine](https://teachablemachine.withgoogle.com/). The model is designed to classify images of waste into specific categories to assist with automated recycling and sorting.

## 🚀 Model Link

You can test the live model here: [https://teachablemachine.withgoogle.com/models/Y_IvVKWMA/](https://teachablemachine.withgoogle.com/models/Y_IvVKWMA/)

## 📊 Model Details

* **Model Type:** Image Classification
* **Framework:** TensorFlow.js / Keras
* **Classes:** - `Plastic`
* `Paper`
* `Metal`
* `Glass`
* `Trash` (General Waste)



## 🛠️ How to Use

### 1. Web Implementation (JavaScript)

You can integrate this model into any website using the Teachable Machine image library.

```html
<div>Teachable Machine Image Model</div>
<button type="button" onclick="init()">Start</button>
<div id="webcam-container"></div>
<div id="label-container"></div>

<script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@latest/dist/tf.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/@teachablemachine/image@latest/dist/teachablemachine-image.min.js"></script>
<script type="text/javascript">
    const URL = "https://teachablemachine.withgoogle.com/models/Y_IvVKWMA/";

    let model, webcam, labelContainer, maxPredictions;

    async function init() {
        const modelURL = URL + "model.json";
        const metadataURL = URL + "metadata.json";

        model = await tmImage.load(modelURL, metadataURL);
        maxPredictions = model.getTotalClasses();

        const flip = true; 
        webcam = new tmImage.Webcam(200, 200, flip); 
        await webcam.setup(); 
        await webcam.play();
        window.requestAnimationFrame(loop);

        document.getElementById("webcam-container").appendChild(webcam.canvas);
        labelContainer = document.getElementById("label-container");
        for (let i = 0; i < maxPredictions; i++) {
            labelContainer.appendChild(document.createElement("div"));
        }
    }

    async function loop() {
        webcam.update();
        await predict();
        window.requestAnimationFrame(loop);
    }

    async function predict() {
        const prediction = await model.predict(webcam.canvas);
        for (let i = 0; i < maxPredictions; i++) {
            const classPrediction =
                prediction[i].className + ": " + prediction[i].probability.toFixed(2);
            labelContainer.childNodes[i].innerHTML = classPrediction;
        }
    }
</script>

```

### 2. Python Implementation

If you have downloaded the `keras_model.h5` and `labels.txt` files:

```python
from keras.models import load_model
from PIL import Image, ImageOps
import numpy as np

# Load the model
model = load_model('keras_model.h5')

# Create the array of the right shape to feed into the keras model
data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)

image = Image.open('test_image.jpg')
size = (224, 224)
image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)

image_array = np.asarray(image)
normalized_image_array = (image_array.astype(np.float32) / 127.0) - 1
data[0] = normalized_image_array

# run the inference
prediction = model.predict(data)
print(prediction)

```

## 📁 Files in this Repository

* `model.json` / `keras_model.h5`: The trained weights and architecture.
* `metadata.json`: Contains the class names.
* `labels.txt`: List of the classification labels.

## ⚖️ License

This project is for educational purposes. Feel free to use it for your own recycling-tech experiments!
