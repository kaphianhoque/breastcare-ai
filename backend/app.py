from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

import os
import traceback

from predict import predict


app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = "uploads"

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)


@app.route("/")
def home():
    return jsonify({
        "message": "BreastCare AI Backend Running"
    })


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(
        UPLOAD_FOLDER,
        filename
    )


@app.route("/predict", methods=["POST"])
def predict_image():

    print("\n==============================")
    print("POST /predict called")

    try:

        if "image" not in request.files:

            print("No image in request")

            return jsonify({
                "error": "No image uploaded"
            }), 400

        image = request.files["image"]

        if image.filename == "":
            return jsonify({
                "error": "No image selected"
            }), 400

        filename = secure_filename(
            image.filename
        )
-=
        print("Filename:", filename)

        image_path = os.path.join(
            UPLOAD_FOLDER,
            filename
        )

        image.save(image_path)

        print("Saved to:", image_path)

        result = predict(
            image_path
        )

        # URL React can use to display Grad-CAM
        result["gradcam_url"] = (
            f"http://127.0.0.1:5000/uploads/"
            f"{result['gradcam_filename']}"
        )

        print("Prediction successful.")
        print(result)

        return jsonify(result)

    except Exception as e:

        print("\n========== BACKEND ERROR ==========")

        traceback.print_exc()

        return jsonify({
            "error": str(e)
        }), 500


if __name__ == "__main__":
    app.run(
        debug=True
    )