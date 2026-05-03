from time import time
from config import *
from function import to_hms

import torch
import torch.nn as nn
import torchvision.transforms as transforms

def cnn_vit(epochs, patch_size, trainset, testset, dataset_name):
    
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
    print(f"patch_size {patch_size}: Running CNN+Transformer (Extended Method)")
    print(f"\rEpoch 0/{epochs}", end="")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size)

    class Hybrid(nn.Module):
        def __init__(self):
            super().__init__()

            self.cnn = nn.Sequential(
                nn.Conv2d(3,64,3,padding=1), nn.ReLU(),
                nn.Conv2d(64,64,3,padding=1), nn.ReLU(),
                nn.MaxPool2d(2),

                nn.Conv2d(64,cnn_out_channels,3,padding=1), nn.ReLU(),
                nn.MaxPool2d(2)
            )

            reduced_size = image_size // 4
            num_patches = (reduced_size // patch_size) ** 2

            self.patch_embed = nn.Conv2d(
                cnn_out_channels, embed_dim,
                kernel_size=patch_size, stride=patch_size
            )

            self.cls_token = nn.Parameter(torch.randn(1,1,embed_dim))
            self.pos_embed = nn.Parameter(torch.randn(1,num_patches+1,embed_dim))

            encoder = nn.TransformerEncoderLayer(embed_dim, num_heads, embed_dim*4, 0.1, batch_first=True)
            self.transformer = nn.TransformerEncoder(encoder, num_layers)

            self.head = nn.Linear(embed_dim, num_classes)

        def forward(self, x):
            x = self.cnn(x)
            x = self.patch_embed(x).flatten(2).transpose(1,2)

            B = x.shape[0]
            cls = self.cls_token.expand(B,-1,-1)

            x = torch.cat((cls,x), dim=1) + self.pos_embed
            x = self.transformer(x)

            return self.head(x[:,0])

    model = Hybrid().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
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