from predict import predict

images = [
    "uploads/benign.jpg",
    "uploads/malignant.jpg",
    "uploads/normal.jpg"      # remove this line if you don't have normal.jpg
]

for img in images:

    print("\n" + "=" * 60)
    print("Testing:", img)

    try:
        result = predict(img)

        print("Prediction :", result["prediction"])
        print("Confidence :", result["confidence"])

        print("Probabilities:")
        print(result["probabilities"])

    except Exception as e:
        print("ERROR:", e)