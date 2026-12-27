import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch import nn



train_data = datasets.MNIST(root = "data", train=True, download=True, transform= transforms.ToTensor())


train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
images, labels = next(iter(train_loader))
print(images.shape)
print(labels.shape)

print(f"Adding convolutional network,")
conv = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=5)

out = conv(images)
print(out.shape)
print(sum(p.numel() for p in conv.parameters() ))

pool = nn.MaxPool2d(kernel_size=2)

X = conv(images)
print(X.shape)
X = pool(X)
print(X.shape)

model = nn.Sequential(
    nn.Conv2d(1,8,kernel_size=3),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(8,16,kernel_size=3),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Flatten(),
    nn.Linear(400, 10)
)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

output = model(images)
loss = loss_fn(output, labels)
print("Before :", loss.item())


optimizer.zero_grad()
loss.backward()
optimizer.step()

loss = loss_fn(model(images), labels)
print("after :",loss.item())


for epoch in range(3):
    for images, labels in train_loader:
        output = model(images)
        loss = loss_fn(output, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(epoch + 1, loss.item())

test_data = datasets.MNIST(root="data", train=False, download=True, transform=transforms.ToTensor())

test_loader = DataLoader(test_data, batch_size=64)

correct = 0
model.eval()
with torch.no_grad():
    for images, labels in test_loader:
        output = model(images)
        prediction = output.argmax(dim=1)
        correct += (prediction == labels).sum().item()


print("accuracy : ", correct/ len(test_data) * 100)

