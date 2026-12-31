import os
import sys

import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from torchvision import transforms

from predict import load_model, predict


def prepare(path):
    """Make your photo or drawing look like an MNIST digit."""
    img = Image.open(path).convert("L")  # grayscale

    # MNIST is a white digit on black. Invert if the background is light.
    pixels = list(img.getdata())
    if sum(pixels) / len(pixels) > 127:
        img = ImageOps.invert(img)

    # remove faint background noise, then crop around the digit
    img = img.point(lambda p: p if p > 80 else 0)
    box = img.getbbox()
    if box is None:
        raise SystemExit("No digit found. Use a thick, dark pen on white paper.")
    img = img.crop(box)

    # fit inside 20x20 and centre it on a 28x28 black image
    img.thumbnail((20, 20))
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(img, ((28 - img.width) // 2, (28 - img.height) // 2))
    return transforms.ToTensor()(canvas)  # [1,28,28]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "digit.png"
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found.")

    image = prepare(path)
    digit, confidence = predict(load_model(), image)
    print(f"predicted: {digit} ({confidence:.2f}% confidence)")

    plt.imshow(image.squeeze(), cmap="gray")
    plt.title(f"what the model sees: predicted {digit}")
    plt.show()


if __name__ == "__main__":
    main()