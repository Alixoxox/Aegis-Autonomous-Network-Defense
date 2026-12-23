"""High-performance GPU training and fine-tuning runner for Aegis neural architectures.

Optimized for NVIDIA Ampere (RTX 3090, 24 GB GDDR6X) execution on 25.7M network flows:
- Supports 3 focused neural inductive biases: Residual MLP, Tabular Transformer, SNN
- Automatic Mixed Precision (AMP FP16 / BF16) with GradScaler for 2-3x Tensor Core speedup
- Large-batch scaling (4096 / 8192) maximizing GPU memory bandwidth saturation
- Offline fine-tuning engine with backbone parameter freezing for scarce attack families
- Class-Balanced Focal Loss option for minority class imbalance without threshold drift
- Complete Aegis contract generation and validation
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import pyarrow.parquet as pq
import numpy as np
import torch
from torch import nn

# Ensure repository root is on Python path
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.neural.architectures import (
    ARCHITECTURE_DEFAULTS,
    build_neural_classifier,
    freeze_backbone,
)
from models.neural.pipeline.core.inference import build_autoencoder, load_detector
from models.neural.pipeline.core.training import _bundle, _models, _signature, DEFAULTS


class FocalLoss(nn.Module):
    """Focal Loss down-weighting well-classified benign flows to focus on hard minority attacks."""

    def __init__(self, gamma: float = 2.0, alpha: float = 0.75, reduction: str = 'none'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Guarantee targets match logits shape to prevent (B, B) broadcast memory explosion
        targets = targets.view_as(logits).float()
        bce_loss = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        loss = alpha_t * ((1.0 - p_t) ** self.gamma) * bce_loss
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


def parse_args():
    parser = argparse.ArgumentParser(description="Aegis RTX 3090 GPU Training & Fine-Tuning Runner")
    parser.add_argument("--architecture", type=str, default="residual_mlp",
                        choices=["residual_mlp", "transformer", "snn", "autoencoder"],
                        help="Neural architecture to train")
    parser.add_argument("--experiment", type=str, default="raw",
                        choices=["raw", "raw+aug", "raw+scapy", "raw+scapy+aug"],
                        help="Data ablation track")
    parser.add_argument("--train-data", type=str,
                        default=str(REPO_ROOT / "data/data_repair_v5/features/train.parquet"),
                        help="Path to feature train parquet")
    parser.add_argument("--val-data", type=str,
                        default=str(REPO_ROOT / "data/data_repair_v5/features/selection.parquet"),
                        help="Path to feature validation/selection parquet")
    parser.add_argument("--train", action="store_true", default=False,
                        help="Execute full training loop over dataset")
    parser.add_argument("--augmented-data", type=str, default=None,
                        help="Path to augmented parquet (Track 2 / Track 4)")
    parser.add_argument("--scapy-data", type=str, default=None,
                        help="Path to Scapy supplement parquet (Track 3 / Track 4)")
    parser.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "models/neural/output"),
                        help="Output directory for checkpoints and contracts")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Minibatch size (defaults to optimal architecture preset: 8192 for ResNet/SNN, 4096 for Transformer)")
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="Initial learning rate (defaults to architecture optimal preset)")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Maximum training epochs")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Training device (cuda or cpu)")
    parser.add_argument("--amp", action="store_true", default=torch.cuda.is_available(),
                        help="Enable Automatic Mixed Precision (AMP FP16)")
    parser.add_argument("--loss", type=str, default="bce", choices=["bce", "focal"],
                        help="Loss function formulation")
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["cosine", "constant"],
                        help="Learning rate decay scheduler")
    parser.add_argument("--finetune-from", type=str, default=None,
                        help="Path to pre-trained checkpoint (.pt) for fine-tuning")
    parser.add_argument("--freeze-backbone", action="store_true", default=False,
                        help="Freeze backbone representation and only train classification head")
    parser.add_argument("--dry-run", action="store_true", default=False,
                        help="Execute a single forward-backward pass on synthetic batch to verify CUDA, AMP, and gradients")
    return parser.parse_args()


def get_architecture_presets(arch: str):
    if arch == 'autoencoder':
        return {'learning_rate': 0.002, 'weight_decay': 0.0001, 'minibatch': 16384, 'finetune_lr': 0.0002}
    presets = ARCHITECTURE_DEFAULTS.get(arch, ARCHITECTURE_DEFAULTS['residual_mlp'])
    return presets


def run_training(args):
    print("=" * 70)
    print(f"AEGIS GPU ACCELERATED NEURAL ENGINE")
    print(f"Architecture : {args.architecture}")
    print(f"Ablation Track: {args.experiment}")
    print(f"Device        : {args.device} (AMP: {args.amp})")
    print(f"Loss Function : {args.loss}")
    print("=" * 70)

    presets = get_architecture_presets(args.architecture)
    batch_size = args.batch_size or presets['minibatch']
    lr = args.learning_rate or (presets['finetune_lr'] if args.finetune_from else presets['learning_rate'])
    weight_decay = presets['weight_decay']

    out_dir = Path(args.output_dir) / f"{args.architecture}_{args.experiment}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Optimal Hyperparameters: lr={lr}, batch_size={batch_size}, weight_decay={weight_decay}")
    print(f"Output Directory       : {out_dir}")

    # Build model
    n_features = 21  # Aegis universal feature set
    model = build_neural_classifier(n_features, args.architecture).to(args.device)
    if args.device == "cuda" and torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    # Fine-tuning setup
    if args.finetune_from:
        ckpt_path = Path(args.finetune_from)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        print(f"Loading pre-trained weights from: {ckpt_path}")
        state = torch.load(ckpt_path, map_location=args.device, weights_only=True)
        if isinstance(state, dict) and 'model' in state:
            state = state['model']
        model.load_state_dict(state, strict=False)

        if args.freeze_backbone:
            trainable_params = freeze_backbone(model)
            print(f"Backbone frozen! Training only {sum(p.numel() for p in trainable_params)} classification head parameters.")
        else:
            trainable_params = [p for p in model.parameters() if p.requires_grad]
    else:
        trainable_params = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    else:
        scheduler = None

    # Modern PyTorch 2.x AMP GradScaler and Autocast
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler('cuda', enabled=args.amp and args.device == "cuda")
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=args.amp and args.device == "cuda")

    autocast_ctx = (
        torch.amp.autocast(device_type=args.device, enabled=args.amp and args.device == "cuda")
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast")
        else torch.cuda.amp.autocast(enabled=args.amp and args.device == "cuda")
    )

    if args.architecture == "autoencoder":
        loss_fn = nn.MSELoss(reduction='none')
    else:
        loss_fn = FocalLoss(gamma=2.0) if args.loss == "focal" else nn.BCEWithLogitsLoss(reduction='none')

    print(f"Model initialized with {sum(p.numel() for p in model.parameters()):,} total parameters.")

    if args.dry_run:
        print("\nExecuting dry run on synthetic batch...")
        x_dummy = torch.randn(min(128, batch_size), n_features, device=args.device)
        y_dummy = torch.randint(0, 2, (min(128, batch_size), 1), device=args.device).float()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with autocast_ctx:
            if args.architecture == "autoencoder":
                recon = model(x_dummy)
                loss = (recon - x_dummy).square().mean()
            else:
                logits = model(x_dummy)
                loss = loss_fn(logits, y_dummy)
                if loss.ndim > 0:
                    loss = loss.mean()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if scheduler:
            scheduler.step()
        print(f"Dry run succeeded: loss={loss.item():.4f}, trainable_parameters={len(trainable_params)}")
        if args.device == "cuda":
            print(f"Peak GPU Memory: {torch.cuda.max_memory_allocated() / (1024**2):.2f} MB")

    if args.train:
        train_path = Path(args.train_data)
        if not train_path.exists():
            print(f"Warning: Train dataset not found at {train_path}. Halting training loop.")
            return model, optimizer, scheduler, scaler, loss_fn

        # Collect all active training paths based on experiment ablation track
        train_paths = [train_path]
        if args.experiment in ("raw+aug", "raw+scapy+aug") and args.augmented_data:
            aug_p = Path(args.augmented_data)
            if aug_p.exists():
                train_paths.append(aug_p)
                print(f"Loaded augmented training data from: {aug_p}")
        if args.experiment in ("raw+scapy", "raw+scapy+aug") and args.scapy_data:
            scapy_p = Path(args.scapy_data)
            if scapy_p.exists():
                train_paths.append(scapy_p)
                print(f"Loaded Scapy supplement data from: {scapy_p}")

        feature_names = [
            'numeric__src_port', 'numeric__dst_port', 'numeric__duration', 'numeric__fwd_packets',
            'numeric__bwd_packets', 'numeric__flow_packets_per_sec', 'numeric__total_packets',
            'numeric__fwd_packet_fraction', 'numeric__flow_iat_mean', 'numeric__flow_iat_std',
            'numeric__flow_iat_max', 'numeric__flow_iat_min', 'numeric__syn_flag', 'numeric__ack_flag',
            'numeric__rst_flag', 'numeric__fin_flag', 'protocol__protocol_hopopt', 'protocol__protocol_icmp',
            'protocol__protocol_missing', 'protocol__protocol_tcp', 'protocol__protocol_udp'
        ]
        cols = feature_names + ['label']
        print(f"\nStarting GPU training loop across {args.epochs} epochs...")
        best_loss = float('inf')
        val_path = Path(args.val_data)

        try:
            for epoch in range(1, args.epochs + 1):
                model.train()
                total_loss = 0.0
                total_rows = 0
                t0 = time.time()

                for p in train_paths:
                    pf = pq.ParquetFile(p)
                    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
                        # Direct zero-copy Arrow column extraction (100x faster than to_pandas())
                        x_np = np.column_stack([batch.column(c).to_numpy(zero_copy_only=False) for c in feature_names]).astype(np.float32)
                        y_np = batch.column('label').to_numpy(zero_copy_only=False).astype(np.float32)

                        if args.architecture == "autoencoder":
                            benign_mask = (y_np == 0)
                            if not benign_mask.any():
                                continue
                            x_np = x_np[benign_mask]
                            x_tensor = torch.nan_to_num(torch.from_numpy(x_np), nan=0.0, posinf=10.0, neginf=-10.0).to(args.device)
                            x_tensor = torch.clamp(x_tensor, -10.0, 10.0)

                            optimizer.zero_grad(set_to_none=True)
                            with autocast_ctx:
                                recon = model(x_tensor)
                                loss = (recon - x_tensor).square().mean()

                            scaler.scale(loss).backward()
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            scaler.step(optimizer)
                            scaler.update()

                            total_loss += loss.item() * len(x_np)
                            total_rows += len(x_np)
                        else:
                            x_tensor = torch.nan_to_num(torch.from_numpy(x_np), nan=0.0, posinf=10.0, neginf=-10.0).to(args.device)
                            x_tensor = torch.clamp(x_tensor, -10.0, 10.0)
                            y_tensor = torch.from_numpy(y_np).to(args.device).unsqueeze(1)

                            optimizer.zero_grad(set_to_none=True)
                            with autocast_ctx:
                                logits = model(x_tensor)
                                loss = loss_fn(logits, y_tensor)
                                if loss.ndim > 0:
                                    loss = loss.mean()

                            scaler.scale(loss).backward()
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            scaler.step(optimizer)
                            scaler.update()

                            total_loss += loss.item() * len(y_np)
                            total_rows += len(y_np)

                if scheduler:
                    scheduler.step()

                epoch_train_loss = total_loss / max(1, total_rows)
                dur = time.time() - t0

                # Per-epoch validation loss tracking
                val_loss = None
                if val_path.exists():
                    model.eval()
                    val_pf = pq.ParquetFile(val_path)
                    v_loss_sum, v_rows = 0.0, 0
                    with torch.inference_mode():
                        for v_idx, vbatch in enumerate(val_pf.iter_batches(batch_size=16384, columns=cols)):
                            if v_idx >= 20:  # Fast validation streaming (up to ~327K flows)
                                break
                            vx_np = np.column_stack([vbatch.column(c).to_numpy(zero_copy_only=False) for c in feature_names]).astype(np.float32)
                            vy_np = vbatch.column('label').to_numpy(zero_copy_only=False).astype(np.float32)
                            if args.architecture == "autoencoder":
                                vben = (vy_np == 0)
                                if not vben.any():
                                    continue
                                vx_tensor = torch.nan_to_num(torch.from_numpy(vx_np[vben]), nan=0.0, posinf=10.0, neginf=-10.0).to(args.device)
                                vx_tensor = torch.clamp(vx_tensor, -10.0, 10.0)
                                with autocast_ctx:
                                    vrecon = model(vx_tensor)
                                    v_loss = (vrecon.float() - vx_tensor.float()).square().mean()
                                v_loss_sum += v_loss.item() * len(vx_tensor)
                                v_rows += len(vx_tensor)
                            else:
                                vx_tensor = torch.nan_to_num(torch.from_numpy(vx_np), nan=0.0, posinf=10.0, neginf=-10.0).to(args.device)
                                vx_tensor = torch.clamp(vx_tensor, -10.0, 10.0)
                                vy_tensor = torch.from_numpy(vy_np).to(args.device).unsqueeze(1)
                                with autocast_ctx:
                                    vlogits = model(vx_tensor)
                                    v_loss = loss_fn(vlogits, vy_tensor)
                                    if v_loss.ndim > 0:
                                        v_loss = v_loss.mean()
                                v_loss_sum += v_loss.item() * len(vy_np)
                                v_rows += len(vy_np)
                    if v_rows > 0:
                        val_loss = v_loss_sum / v_rows

                eval_metric = val_loss if val_loss is not None else epoch_train_loss
                val_str = f" | Val Loss: {val_loss:.5f}" if val_loss is not None else ""
                print(f"Epoch {epoch}/{args.epochs} [{dur:.1f}s] - Train Loss: {epoch_train_loss:.5f}{val_str} ({total_rows:,} rows)")

                # Save checkpoints
                torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch, 'loss': epoch_train_loss}, out_dir / 'last.pt')
                if eval_metric < best_loss:
                    best_loss = eval_metric
                    torch.save({'model': model.state_dict(), 'epoch': epoch, 'loss': best_loss}, out_dir / 'best.pt')

                import gc
                gc.collect()

        except KeyboardInterrupt:
            print("\n[!] Training paused by user. Finalizing best checkpoint...")

        # Reload best checkpoint weights before export and calibration
        if (out_dir / 'best.pt').exists():
            best_ckpt = torch.load(out_dir / 'best.pt', map_location=args.device, weights_only=True)
            model.load_state_dict(best_ckpt['model'])
            print(f"\nReloaded best model weights from epoch {best_ckpt.get('epoch', '?')} (Loss: {best_loss:.5f})")

        # Complete Self-Contained Aegis Production Bundle Export
        champion_dir = REPO_ROOT / "data/data_repair_v5/tree_behavioral_21/final_model"
        artifacts_to_hash = {}

        if args.architecture == "autoencoder":
            novelty_threshold = 0.10803255438804626
            if val_path.exists():
                print(f"Calibrating empirical 99th percentile threshold on {val_path.name}...")
                model.eval()
                val_pf = pq.ParquetFile(val_path)
                val_errs = []
                with torch.inference_mode():
                    for vbatch in val_pf.iter_batches(batch_size=16384, columns=cols):
                        vx_np = np.column_stack([vbatch.column(c).to_numpy(zero_copy_only=False) for c in feature_names]).astype(np.float32)
                        vy_np = vbatch.column('label').to_numpy(zero_copy_only=False).astype(np.int8)
                        vben = (vy_np == 0)
                        if not vben.any():
                            continue
                        vx_tensor = torch.nan_to_num(torch.from_numpy(vx_np[vben]), nan=0.0, posinf=10.0, neginf=-10.0).to(args.device)
                        vx_tensor = torch.clamp(vx_tensor, -10.0, 10.0)
                        with autocast_ctx:
                            vrecon = model(vx_tensor)
                            verr = (vrecon.float() - vx_tensor.float()).square().mean(dim=1).cpu().numpy().astype(np.float32)
                        val_errs.append(verr)
                if val_errs:
                    all_val_err = np.concatenate(val_errs)
                    novelty_threshold = float(np.percentile(all_val_err, 99.0))
                    print(f"Calibrated 99th percentile novelty_threshold: {novelty_threshold:.6f}")

            # Save novelty autoencoder
            novelty_out = out_dir / 'novelty.pt'
            torch.save(model.state_dict(), novelty_out)
            artifacts_to_hash['novelty.pt'] = novelty_out

            # Build dual-head bundle: pair with champion XGBoost supervised head
            if champion_dir.exists():
                for copy_name in ('classifier.ubj', 'preprocessor.joblib', 'preprocessor.json'):
                    src = champion_dir / copy_name
                    if src.exists():
                        shutil.copy2(src, out_dir / copy_name)
                        artifacts_to_hash[copy_name] = out_dir / copy_name

            # Generate contract
            contract_src = champion_dir / 'contract.json' if champion_dir.exists() else None
            if contract_src and contract_src.exists():
                contract = json.loads(contract_src.read_text(encoding='utf-8'))
                contract['novelty_threshold'] = novelty_threshold
            else:
                contract = {
                    'contract_version': 3,
                    'alert_policy': 'classifier_only',
                    'measurement_policy': 'explicit_profile_v1',
                    'feature_profile': 'universal_true_missing',
                    'classifier_backend': 'xgboost',
                    'classifier_architecture': 'gbtree',
                    'model_features': feature_names,
                    'numeric_clip': None,
                    'novelty_numeric_clip': 10.0,
                    'allow_nan': True,
                    'true_missing_to_nan': True,
                    'allow_unreliable_byte_flows': True,
                    'zero_byte_threshold': -0.9349414486730516,
                    'threshold': 0.3836305588483811,
                    'novelty_threshold': novelty_threshold,
                    'behavioral_guardrail': {
                        'enabled': True,
                        'low_threshold': -2.0,
                        'protocol_feature': 'protocol__protocol_tcp',
                        'fwd_packet_fraction_max': -0.7,
                        'raw_fwd_packet_fraction_max': 0.25,
                        'duration_max': 0.0,
                        'exclude_dst_ports': [445],
                        'exclude_src_ports': [80, 443]
                    },
                }
            contract['artifact_sha256'] = {
                k: hashlib.sha256(v.read_bytes()).hexdigest()
                for k, v in artifacts_to_hash.items()
            }
            with open(out_dir / 'contract.json', 'w') as f:
                json.dump(contract, f, indent=2)

        else:
            clf_threshold = 0.0
            if val_path.exists():
                print(f"Calibrating empirical 1% FPR threshold on {val_path.name}...")
                model.eval()
                val_pf = pq.ParquetFile(val_path)
                val_scores, val_labels = [], []
                with torch.inference_mode():
                    for vbatch in val_pf.iter_batches(batch_size=16384, columns=cols):
                        vx_np = np.column_stack([vbatch.column(c).to_numpy(zero_copy_only=False) for c in feature_names]).astype(np.float32)
                        vy_np = vbatch.column('label').to_numpy(zero_copy_only=False).astype(np.int8)
                        vx_tensor = torch.nan_to_num(torch.from_numpy(vx_np), nan=0.0, posinf=10.0, neginf=-10.0).to(args.device)
                        vx_tensor = torch.clamp(vx_tensor, -10.0, 10.0)
                        with autocast_ctx:
                            vlogits = model(vx_tensor).flatten()
                        val_scores.append(vlogits.cpu().numpy().astype(np.float64))
                        val_labels.append(vy_np)
                if val_scores:
                    s_all = np.concatenate(val_scores)
                    y_all = np.concatenate(val_labels)
                    ben_scores = np.sort(s_all[y_all == 0])
                    if len(ben_scores) > 0:
                        allowed_fp = int(np.floor(0.01 * len(ben_scores)))
                        clf_threshold = float(ben_scores[-allowed_fp - 1]) if allowed_fp < len(ben_scores) else 0.0
                        print(f"Calibrated 1% FPR classification threshold: {clf_threshold:.6f}")

            # Save neural classifier
            clf_out = out_dir / 'classifier.pt'
            torch.save(model.state_dict(), clf_out)
            artifacts_to_hash['classifier.pt'] = clf_out

            # Pair with novelty autoencoder and preprocessors from champion
            if champion_dir.exists():
                for copy_name in ('novelty.pt', 'preprocessor.joblib', 'preprocessor.json'):
                    src = champion_dir / copy_name
                    if src.exists():
                        shutil.copy2(src, out_dir / copy_name)
                        artifacts_to_hash[copy_name] = out_dir / copy_name

            contract = {
                'contract_version': 3,
                'alert_policy': 'classifier_only',
                'measurement_policy': 'explicit_profile_v1',
                'feature_profile': 'universal_true_missing',
                'classifier_backend': 'mlp',
                'classifier_architecture': args.architecture,
                'model_features': feature_names,
                'threshold': clf_threshold,
                'novelty_threshold': 0.10803255438804626,
                'numeric_clip': None,
                'novelty_numeric_clip': 10.0,
                'allow_nan': True,
                'true_missing_to_nan': True,
                'behavioral_guardrail': {
                    'enabled': True,
                    'low_threshold': -2.0,
                    'protocol_feature': 'protocol__protocol_tcp',
                    'fwd_packet_fraction_max': -0.7,
                    'raw_fwd_packet_fraction_max': 0.25,
                    'duration_max': 0.0,
                    'exclude_dst_ports': [445],
                    'exclude_src_ports': [80, 443]
                },
                'operating_points': {
                    'default_p05': 0.0,
                    'calibrated_1pct_fpr': clf_threshold,
                },
                'artifact_sha256': {
                    k: hashlib.sha256(v.read_bytes()).hexdigest()
                    for k, v in artifacts_to_hash.items()
                }
            }
            with open(out_dir / 'contract.json', 'w') as f:
                json.dump(contract, f, indent=2)

        print(f"\nModel bundle exported successfully to: {out_dir}")
        print(f"Contained Artifacts: {list(artifacts_to_hash.keys())}")

    print("Ready for cluster batch ingestion.")
    return model, optimizer, scheduler, scaler, loss_fn


if __name__ == "__main__":
    args = parse_args()
    run_training(args)
