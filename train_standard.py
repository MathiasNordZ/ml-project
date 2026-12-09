"""Train a standard (clean-data) CIFAR-10 ResNet-18 baseline."""

import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

from models import resnet18


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--data_dir', default='./data')
    parser.add_argument(
        '--checkpoint',
        default='./checkpoint_from_scratch/basic_training',
        help='Output checkpoint path; format is compatible with compare_with_baseline.py',
    )
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f'Training standard CIFAR-10 ResNet-18 on {device}')

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    test_transform = transforms.ToTensor()

    train_data = torchvision.datasets.CIFAR10(
        root=args.data_dir, train=True, download=True, transform=train_transform
    )
    test_data = torchvision.datasets.CIFAR10(
        root=args.data_dir, train=False, download=True, transform=test_transform
    )
    train_loader = torch.utils.data.DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers,
    )
    test_loader = torch.utils.data.DataLoader(
        test_data, batch_size=256, shuffle=False,
        num_workers=args.num_workers,
    )

    model = resnet18(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += logits.argmax(dim=1).eq(labels).sum().item()
            total += labels.size(0)

        scheduler.step()

        model.eval()
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                test_correct += logits.argmax(dim=1).eq(labels).sum().item()
                test_total += labels.size(0)

        print(
            f'Epoch {epoch + 1}/{args.epochs}: '
            f'train loss {total_loss / total:.4f}, '
            f'train accuracy {100 * correct / total:.2f}%, '
            f'test accuracy {100 * test_correct / test_total:.2f}%'
        )

    os.makedirs(os.path.dirname(args.checkpoint) or '.', exist_ok=True)
    torch.save({'net': model.state_dict(), 'epoch': args.epochs}, args.checkpoint)
    print(f'Saved standard-model checkpoint to {args.checkpoint}')


if __name__ == '__main__':
    main()
