import copy
import math
from dataclasses import asdict

import torch
from torch import nn, optim

from model import NUM_CLASSES
from schemas import History, selection_score
from utils import (
    compute_metrics,
    get_rng_state,
    plot_metric,
    set_rng_state,
    write_history,
)


def warmup_cosine(warmup_steps, total_steps):
    """Learning rate factor per step: linear warmup, then cosine decay to zero."""

    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    return factor


def train_model(model, train_loader, val_loader, fold, output_dir, args, save=False):
    train_history = History()
    val_history = History()
    lrs = []
    best_score = float("-inf")
    epochs_without_improvement = 0
    start_epoch = 0
    device = next(model.parameters()).device
    use_amp = args.amp and device.type == "cuda"
    num_classes = NUM_CLASSES
    # SubjectSampler draws equally from every subject, so weight by subjects per class.
    subject_labels = train_loader.dataset.dataset.groupby("Subject")["Label"].first()
    fold_labels = torch.tensor(subject_labels.to_numpy())
    counts = torch.bincount(fold_labels, minlength=num_classes).float()
    class_weights = counts.sum() / (num_classes * counts.clamp(min=1))
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device), label_smoothing=args.label_smoothing
    )
    # Model selection uses the plain loss, so it does not depend on the smoothing.
    val_criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    backbone_params, head_params = model.parameter_groups()
    optimizer = optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr},
            {"params": head_params, "lr": args.lr * args.head_lr_mult},
        ],
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = len(train_loader)
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer,
        warmup_cosine(
            args.warmup_epochs * steps_per_epoch, args.epochs * steps_per_epoch
        ),
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    # Exponential moving average of the weights, validated and saved instead of the
    # raw weights when --ema is above 0.
    ema_model = copy.deepcopy(model).requires_grad_(False) if args.ema > 0 else None
    eval_model = ema_model or model
    last_path = output_dir / f"last_fold_{fold}.pt"
    history_path = output_dir / f"history_fold_{fold}.csv"
    if last_path.exists():
        state = torch.load(last_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        if ema_model is not None:
            ema_model.load_state_dict(state["ema"])
        train_history = History(**state["train_history"])
        val_history = History(**state["val_history"])
        lrs = state["lrs"]
        best_score = state["best_score"]
        epochs_without_improvement = state["epochs_without_improvement"]
        set_rng_state(state["rng"], train_loader.generator)
        start_epoch = state["epoch"] + 1
        print(f"fold {fold}: resuming at epoch {start_epoch}")
    for epoch in range(start_epoch, args.epochs):
        if epochs_without_improvement >= args.patience:
            print(
                f"fold {fold}: early stopping, no improvement for {args.patience} epochs"
            )
            break

        lr = optimizer.param_groups[0]["lr"]
        model.train()
        running_loss = 0.0
        total = 0
        train_logits = []
        train_labels = []
        train_subjects = []

        for batch in train_loader:
            inputs = train_loader.dataset.model_input(
                batch["image"].to(device, non_blocking=True)
            )
            labels = batch["target"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            # calc more metrics if needed

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if ema_model is not None:
                update_ema(ema_model, model, args.ema)

            running_loss += loss.item() * inputs.size(0)
            total += inputs.size(0)
            train_logits.append(outputs.detach().float().cpu())
            train_labels.append(labels.cpu())
            train_subjects.extend(batch["subject"])

        train_history.append(
            running_loss / total,
            *compute_metrics(
                torch.cat(train_labels), torch.cat(train_logits), train_subjects
            ),
        )
        val_history.append(
            *validate_model(eval_model, val_loader, val_criterion, use_amp)
        )

        val_loss = val_history.loss[-1]
        lrs.append(lr)
        if selection_score(val_history) > best_score:
            best_score = selection_score(val_history)
            epochs_without_improvement = 0
            if save:
                output_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    eval_model.state_dict(), output_dir / f"best_model_fold_{fold}.pt"
                )
        else:
            epochs_without_improvement += 1

        if save:
            output_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = last_path.with_suffix(".tmp")
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "ema": ema_model.state_dict() if ema_model is not None else None,
                    "train_history": asdict(train_history),
                    "val_history": asdict(val_history),
                    "lrs": lrs,
                    "best_score": best_score,
                    "epochs_without_improvement": epochs_without_improvement,
                    "rng": get_rng_state(train_loader.generator),
                    "epoch": epoch,
                },
                tmp_path,
            )
            tmp_path.replace(last_path)
            write_history(history_path, lrs, train_history, val_history)

        print(
            f"epoch: {epoch} |",
            f"lr: {lr:.1e} |",
            f"train loss: {train_history.loss[-1]:.4f} |",
            f"val loss: {val_loss:.4f} |",
            f"val balanced accuracy: {val_history.balanced_accuracy[-1]:.4f} |",
            f"val ROC-AUC: {val_history.roc_auc[-1]:.4f} |",
            f"val subject accuracy: {val_history.subject_accuracy[-1]:.4f} |",
            "val subject balanced accuracy:",
            f"{val_history.subject_balanced_accuracy[-1]:.4f} |",
            f"val subject ROC-AUC: {val_history.subject_roc_auc[-1]:.4f} |",
            f"val subject AP: {val_history.subject_average_precision[-1]:.4f}",
        )

    if save:
        plots = [
            ("loss", "Loss"),
            ("balanced_accuracy", "Balanced Accuracy"),
            ("roc_auc", "ROC-AUC"),
            ("average_precision", "Average Precision"),
            ("subject_balanced_accuracy", "Subject Balanced Accuracy"),
            ("subject_roc_auc", "Subject ROC-AUC"),
            ("subject_average_precision", "Subject Average Precision"),
        ]
        for attr, name in plots:
            plot_metric(
                getattr(train_history, attr),
                getattr(val_history, attr),
                name,
                save_path=output_dir / f"fold_{fold}_{attr}.png",
            )


@torch.no_grad()
def update_ema(ema_model, model, decay):
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.lerp_(param, 1 - decay)
    # BatchNorm statistics are copied as they are.
    for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
        ema_buffer.copy_(buffer)


def validate_model(model, val_loader, criterion, use_amp=False):
    model.eval()
    device = next(model.parameters()).device

    running_loss = 0.0
    total = 0
    all_logits = []
    all_labels = []
    all_subjects = []

    for batch in val_loader:
        inputs = val_loader.dataset.model_input(
            batch["image"].to(device, non_blocking=True)
        )
        labels = batch["target"].to(device, non_blocking=True)

        with torch.no_grad(), torch.autocast(device.type, enabled=use_amp):
            outputs = model(inputs)
            loss = criterion(outputs, labels)

        running_loss += loss.item() * inputs.size(0)
        total += outputs.size(0)
        all_logits.append(outputs.float().cpu())
        all_labels.append(labels.cpu())
        all_subjects.extend(batch["subject"])

    return running_loss / total, *compute_metrics(
        torch.cat(all_labels), torch.cat(all_logits), all_subjects
    )
