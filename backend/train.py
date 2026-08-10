from predict import predict

images = [
    "test_images/benign.jpg",
    "test_images/malignant.jpg",
    "test_images/normal.jpg"
]

for img in images:
    print("=" * 60)
    print("Testing:", img)

    result = predict(img)

    print(result)