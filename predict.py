import fasttext

# Load the trained model
model = fasttext.load_model("models/issue_classifier.bin")

print("=" * 50)
print("FastText Issue Classifier")
print("Type 'exit' to quit")
print("=" * 50)

while True:

    text = input("\nEnter an issue: ")

    if text.lower() == "exit":
        print("\nGoodbye!")
        break

    # Predict label
    labels, probabilities = model.predict(text)

    predicted_label = labels[0].replace("__label__", "")
    confidence = probabilities[0] * 100

    print("\nPrediction :", predicted_label)
    print(f"Confidence : {confidence:.2f}%")