import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch import nn



train_data = datasets.MNIST(root = "data", train=True, download=True, transform= transforms.ToTensor())

#print(train_data)
print(len(train_data))

image, label = train_data[12345]
print(image.shape)
print(label)
plt.imshow(image.squeeze(), cmap="Blues")
plt.title(label)
plt.show()

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
images, labels = next(iter(train_loader))
print(images.shape)
print(labels.shape)

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784,128),
    nn.ReLU(),
    nn.Linear(128,10)
)
output = model(images)
print(output.shape)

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

