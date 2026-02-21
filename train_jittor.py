import argparse
import os
import sys
import csv
import time
import jittor as jt

sys.path.append(os.path.dirname(__file__))

from sparsercnn_jittor.detector_jittor import SparseRCNNLiteJittor, default_sparsercnn_cfg
from sparsercnn_jittor.data_jittor import JittorVOCDataset

def train_one_epoch(model, optimizer, data_loader, epoch, print_freq=50, csv_writer=None):
    model.train()
    running = 0.0
    running_parts = {}
    t0 = time.time()
    
    for i, (images, targets) in enumerate(data_loader):
        loss_dict = model(images, targets)
        
        loss = sum(v for v in loss_dict.values())
        
        optimizer.step(loss)
        
        running += loss.item()
        
        parts = {k: v.item() for k, v in loss_dict.items()}
        for k, v in parts.items():
            running_parts[k] = running_parts.get(k, 0.0) + v
            
        if csv_writer:
            lr = getattr(optimizer, "lr", 0)
            row = {
                "epoch": epoch,
                "iter": i + 1,
                "iter_total": len(data_loader),
                "total_loss": loss.item(),
                "avg_total_loss": running / (i + 1),
                "lr": lr,
                "elapsed_sec": round(time.time() - t0, 4),
            }
            for k in sorted(parts.keys()):
                row[k] = parts[k]
                row[f"avg_{k}"] = running_parts[k] / (i + 1)
            csv_writer.writerow(row)

        if (i + 1) % print_freq == 0 or (i + 1) == len(data_loader):
            avg = running / (i + 1)
            print(f"Epoch {epoch} [{i+1}/{len(data_loader)}] loss: {avg:.4f}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="outputs_jittor")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--num-classes", type=int, default=21)
    parser.add_argument("--num-proposals", type=int, default=100)
    parser.add_argument("--gpu", type=int, default=1, help="Use GPU (1) or CPU (0)")
    args = parser.parse_args()
    
    if args.gpu and jt.has_cuda:
        jt.flags.use_cuda = 1
        print("Using GPU for training.")
    else:
        jt.flags.use_cuda = 0
        print("Using CPU for training.")

    print(f"Jittor Version: {jt.__version__}")
    print(f"Using Data Root: {args.data_root}")
    print(f"Output Dir: {args.output_dir}")

    cfg = default_sparsercnn_cfg()
    cfg.num_classes = args.num_classes
    cfg.num_proposals = args.num_proposals
    
    model = SparseRCNNLiteJittor(cfg=cfg)
    
    optimizer = jt.optim.AdamW(model.parameters(), lr=args.lr)
    
    milestones = [int(args.epochs * 0.75), int(args.epochs * 0.9)]
    scheduler = jt.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)

    train_loader = JittorVOCDataset(args.data_root, batch_size=args.batch_size, shuffle=True)
    
    os.makedirs(args.output_dir, exist_ok=True)
    csv_path = os.path.join(args.output_dir, "loss_log.csv")
    csv_f = open(csv_path, "w", newline="", encoding="utf-8")
    
    print("Initializing header...")
    model.train()
    img_peek, tgt_peek = next(iter(train_loader))
    loss_peek = model(img_peek, tgt_peek)
    part_keys = sorted(loss_peek.keys())
    fieldnames = ["epoch", "iter", "iter_total", "total_loss", "avg_total_loss", "lr", "elapsed_sec"]
    for k in part_keys:
        fieldnames += [k, f"avg_{k}"]
    
    csv_writer = csv.DictWriter(csv_f, fieldnames=fieldnames)
    csv_writer.writeheader()

    for epoch in range(1, args.epochs + 1):
        train_one_epoch(model, optimizer, train_loader, epoch, csv_writer=csv_writer)
        scheduler.step()
        
        # Save checkpoint
        path = os.path.join(args.output_dir, f"model_epoch_{epoch}.pkl")
        model.save(path)
        print(f"Saved: {path}")
    
    csv_f.close()

if __name__ == "__main__":
    main()
