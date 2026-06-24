import fasttext

print("Loading training data...")

# Train the classifier
model = fasttext.train_supervised(
    input="data/train.txt",
    epoch=25,
    lr=1.0,
    wordNgrams=2
)

print("Training completed!")

# Save the model
model.save_model("models/issue_classifier.bin")

print("Model saved successfully!")