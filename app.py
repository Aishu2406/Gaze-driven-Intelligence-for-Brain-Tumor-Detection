from flask import Flask, render_template, request
import numpy as np
import cv2
import tensorflow as tf
import os

from eye_detection import start_eye_detection

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = tf.keras.models.load_model("model.h5")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["file"]

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    img = cv2.imread(filepath)
    img = cv2.resize(img,(128,128))
    img = img / 255.0
    img = np.reshape(img,(1,128,128,3))

    prediction = model.predict(img)

    if prediction[0][0] > 0.5:
        result = "Brain Tumor Detected"
    else:
        result = "No Tumor Detected"

    return render_template(
        "index.html",
        prediction=result,
        image=filepath
    )


@app.route("/eye_scan")
def eye_scan():

    start_eye_detection()

    return render_template("index.html", prediction="Eye Scan Completed")


if __name__ == "__main__":
    app.run(debug=True)