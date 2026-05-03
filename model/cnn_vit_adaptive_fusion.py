from time import time
from config import *
from function import to_hms

import torch
import torch.nn as nn

def cnn_vit_adaptive_fusion(epochs, patch_size, trainset, testset, dataset_name):
    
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
    print(f"patch_size {patch_size}: Running CNN+ViT (Adaptive Patch + Fusion)")
    print(f"\rEpoch 0/{epochs}", end="")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size)

    class Hybrid(nn.Module):
        def __init__(self):
            super().__init__()

            # ---------- CNN ----------
            self.cnn = nn.Sequential(
                nn.Conv2d(3,64,3,padding=1), nn.ReLU(),
                nn.Conv2d(64,64,3,padding=1), nn.ReLU(),
                nn.MaxPool2d(2),

                nn.Conv2d(64,cnn_out_channels,3,padding=1), nn.ReLU(),
                nn.MaxPool2d(2)
            )

            reduced_size = image_size // 4

            # ---------- Adaptive patches ----------
            small_patch = patch_size
            large_patch = patch_size * 2

            self.small_embed = nn.Conv2d(
                cnn_out_channels, embed_dim,
                kernel_size=small_patch, stride=small_patch
            )

            self.large_embed = nn.Conv2d(
                cnn_out_channels, embed_dim,
                kernel_size=large_patch, stride=large_patch
            )

            num_small = (reduced_size // small_patch) ** 2
            num_large = (reduced_size // large_patch) ** 2

            total_patches = num_small + num_large

            # ---------- Transformer ----------
            self.cls_token = nn.Parameter(torch.randn(1,1,embed_dim))
            self.pos_embed = nn.Parameter(torch.randn(1,total_patches+1,embed_dim))

            encoder = nn.TransformerEncoderLayer(
                embed_dim, num_heads, embed_dim*4, 0.1, batch_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder, num_layers)

            # ---------- Heads ----------
            self.cnn_head = nn.Linear(cnn_out_channels, num_classes)
            self.vit_head = nn.Linear(embed_dim, num_classes)

            # ---------- Learnable fusion ----------
            self.alpha = nn.Parameter(torch.tensor(0.5))
            self.beta = nn.Parameter(torch.tensor(0.5))

            self.pool = nn.AdaptiveAvgPool2d((1,1))

        def forward(self, x):
            x = self.cnn(x)

            # ---------- CNN output ----------
            cnn_feat = self.pool(x).flatten(1)
            cnn_out = self.cnn_head(cnn_feat)

            # ---------- Adaptive patch tokens ----------
            small = self.small_embed(x).flatten(2).transpose(1,2)
            large = self.large_embed(x).flatten(2).transpose(1,2)

            tokens = torch.cat((small, large), dim=1)

            B = tokens.shape[0]
            cls = self.cls_token.expand(B,-1,-1)

            tokens = torch.cat((cls, tokens), dim=1) + self.pos_embed
            tokens = self.transformer(tokens)

            vit_out = self.vit_head(tokens[:,0])

            # ---------- Fusion ----------
            return self.alpha * cnn_out + self.beta * vit_out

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

        print(f"\rEpoch {epoch+1}/{epochs} | Acc: {acc:.2f}% | Epoch Time: {to_hms(epoch_time)} | Total Time: {to_hms(total_time)}", end="")

    print()
    print()

    return results