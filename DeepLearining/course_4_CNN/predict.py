import os
import matplotlib.pyplot as plt
import torch
from torchvision import datasets, transforms
from cnn_mnsit import build_model

MODEL_PATH = "mnsit_cnn.pth"

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise SystemExit("mnist_cnn.pth not found. Run cnn_mnist_v2.py first.")
    model = build_model()  # same layers, random weights
    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state)  # put the trained weights in
    model.eval()  # testing mode for BatchNorm and Dropout
    return model
# 2. PREDICT one image
def predict(model, image):
    batch = image.unsqueeze(0)  # [1,28,28] -> [1,1,28,28]
    with torch.no_grad():
        scores = model(batch)  # [1,10]
    probs = torch.softmax(scores, dim=1)
    confidence, digit = probs.max(dim=1)
    return digit.item(), confidence.item() * 100


def main():
    model = load_model()
    test_data = datasets.MNIST(root="data", train=False, download=True,
                               transform=transforms.ToTensor())

    index = int(input("Enter a test image number (0 to 9999): "))
    image, label = test_data[index]
    digit, confidence = predict(model, image)

    print(f"predicted: {digit} ({confidence:.2f}% confidence)")
    print(f"actual: {label}")

    plt.imshow(image.squeeze(), cmap="gray")
    plt.title(f"predicted {digit}, actual {label}")
    plt.show()


if __name__ == "__main__":
    main()