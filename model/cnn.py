from time import time
from config import *
from function import to_hms

import torch
import torch.nn as nn
import torchvision.transforms as transforms

def cnn(epochs, patch_size, trainset, testset, dataset_name):
    
    # ---------- LOAD CONFIG ----------
    cfg = configs[dataset_name]

    batch_size = cfg["batch_size"]
    lr = cfg["lr"]
    image_size = cfg["image_size"]
    num_classes = cfg["num_classes"]

    embed_dim = cfg["embed_dim"]
    num_heads = cfg["num_heads"]
    num_layers = cfg["num_layers"]

    cnn_out_channels = cfg["cnn_out_channels"]
    global_start = time()
    print(f"Running CNN (old method)")
    print(f"\rEpoch 0/{epochs}", end="")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size)

    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3,64,3,padding=1), nn.ReLU(),
                nn.Conv2d(64,64,3,padding=1), nn.ReLU(),
                nn.MaxPool2d(2),

                nn.Conv2d(64,128,3,padding=1), nn.ReLU(),
                nn.Conv2d(128,128,3,padding=1), nn.ReLU(),
                nn.MaxPool2d(2),

                nn.Conv2d(128,256,3,padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d((1,1))
            )

            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(256, num_classes)
            )

        def forward(self, x):
            return self.classifier(self.features(x))

    model = CNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=40, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    results = []

    for epoch in range(epochs):
        model.train()
        epoch_start = time()

        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)

            loss = criterion(model(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        scheduler.step()

        epoch_time = time() - epoch_start
        total_time = time() - global_start

        model.eval()
        correct = total = 0

        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(device), labels.to(device)
                pred = model(images).argmax(1)
                total += labels.size(0)
                correct += (pred == labels).sum().item()

        acc = 100 * correct / total
        results.append((epoch+1, acc, epoch_time, total_time))

        print(f"\rEpoch {epoch+1}/{epochs} | Acc: {acc:.2f}% | Epoch Time: {to_hms(epoch_time)} | Total Time: {to_hms(total_time)}",end="")
    print()
    print()
    return results