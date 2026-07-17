import onnxruntime as ort
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


session = ort.InferenceSession("models/mnist_cnn.onnx")

image = Image.open("images/test_image.png").convert("L")

image = image.resize((28, 28))

image = 255 - np.array(image)
image = image.astype(np.float32) / 255.0

image =  image.reshape(1, 1, 28, 28)

input_name = session.get_inputs()[0].name

output = session.run(None,{input_name: image})

prediction = np.argmax(output[0])

print("predicted Digit:", prediction)

plt.imshow(image.reshape(28, 28), cmap="gray")
plt.title(f"Prediction: {prediction}")
plt.axis("off")
plt.show()
