import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# 1. DATA
def get_loaders(batch_size=64):
    to_tensor = transforms.ToTensor()
    train_data = datasets.MNIST(root="data", train=True, download=True, transform=to_tensor)
    test_data = datasets.MNIST(root="data", train=False, download=True, transform=to_tensor)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=batch_size)
    return train_loader, test_loader


# 2. MODEL
def build_model():
    return nn.Sequential(
        # block 1: [1,28,28] -> [32,14,14]
        nn.Conv2d(1, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),

        # block 2: [32,14,14] -> [64,7,7]
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(2),

        # classifier
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, 10),
    )


# 3. TRAIN one epoch
def train_one_epoch(model, loader, loss_fn, optimizer):
    model.train()  # BatchNorm and Dropout in training mode
    total_loss = 0
    for images, labels in loader:
        output = model(images)
        loss = loss_fn(output, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    return total_loss / len(loader)  # average loss over all batches


# 4. TEST
def evaluate(model, loader):
    model.eval()  # BatchNorm and Dropout in testing mode
    correct = 0
    with torch.no_grad():
        for images, labels in loader:
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
    return correct / len(loader.dataset) * 100


def main():
    torch.manual_seed(42)  # makes runs more repeatable
    train_loader, test_loader = get_loaders()
    model = build_model()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(5):
        loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        accuracy = evaluate(model, test_loader)
        print(f"epoch {epoch + 1}: loss {loss:.4f}, test accuracy {accuracy:.2f}%")

    torch.save(model.state_dict(), "mnist_cnn.pth")
    print("model saved to mnist_cnn.pth")


if __name__ == "__main__":
    main()