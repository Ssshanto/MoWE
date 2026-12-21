import argparse

from wavelet_moe import models
from train import add_split_arguments, main as run_training


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a U-Net variant for ultrasound segmentation."
    )
    parser.add_argument(
        "--model",
        choices=models.__all__,
        default=None,
        help="Model to train (default MoWEUNet).",
    )
    parser.add_argument(
        "--dataset",
        choices=("BUSI", "BUS-UCLM", "UDIAT", "TN3K", "CAMUS"),
        default=None,
        help="Training dataset (default BUSI).",
    )
    parser.add_argument(
        "--tn3k-fold",
        type=int,
        default=None,
        help="TN3K training and validation fold (0 to 4).",
    )
    parser.add_argument(
        "--tn3k-mask-threshold",
        type=int,
        default=None,
        help="Threshold for binary TN3K masks (default 127).",
    )
    add_split_arguments(parser)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for splits and training (default 42).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Maximum training epochs (default 200).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Training batch size (default 28).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Number of data loader workers.",
    )
    parser.add_argument(
        "--early-stopping",
        type=int,
        default=None,
        help="Patience in epochs for validation Dice (default 25, -1 to disable).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Side length of the square input in pixels (default 256).",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Do not print the model summary.",
    )
    parser.add_argument(
        "--gate-warmup-epochs",
        type=int,
        default=None,
        help="Epochs of uniform routing (default 5).",
    )
    parser.add_argument(
        "--gate-temperature",
        type=float,
        default=None,
        help="Initial Gumbel-Softmax temperature (default 1.0).",
    )
    parser.add_argument(
        "--mowe-router-context-enabled",
        action="store_true",
        default=None,
        help="Enable the global context bias in the MoWE router.",
    )
    parser.add_argument(
        "--no-mowe-router-context-enabled",
        action="store_false",
        dest="mowe_router_context_enabled",
        help="Disable the global context bias in the MoWE router.",
    )
    parser.add_argument(
        "--mowe-router-context-reduction",
        type=int,
        default=None,
        help="Channel reduction ratio for the context network (default 8).",
    )
    parser.add_argument(
        "--mowe-router-context-scale",
        type=float,
        default=None,
        help="Scale of the router context bias (default 0.5).",
    )
    parser.add_argument(
        "--gate-balance-weight",
        type=float,
        default=None,
        help="Load-balancing loss weight (default 0.005).",
    )
    parser.add_argument(
        "--fixed-experts",
        nargs="+",
        default=None,
        help="MoWE expert wavelets (default haar db2 db4).",
    )
    parser.add_argument(
        "--wavelet",
        default=None,
        help="Wavelet for FixedDWTUNet (default haar).",
    )
    parser.add_argument(
        "--use-detail-adapter",
        action="store_true",
        default=None,
        help="Enable per-channel gains for wavelet detail coefficients.",
    )
    parser.add_argument(
        "--no-detail-adapter",
        action="store_false",
        dest="use_detail_adapter",
        help="Disable per-channel gains for wavelet detail coefficients.",
    )
    parser.add_argument(
        "--progress-mode",
        choices=("auto", "tqdm", "milestone", "off"),
        default=None,
        help="Progress display during training and evaluation.",
    )
    parser.add_argument(
        "--run-tag",
        required=True,
        help="Suffix for the run ID and output filenames.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training(
        model_name=args.model,
        dataset_name=args.dataset,
        tn3k_fold=args.tn3k_fold,
        tn3k_mask_threshold=args.tn3k_mask_threshold,
        split_train_ratio=args.split_train_ratio,
        split_val_ratio=args.split_val_ratio,
        split_test_ratio=args.split_test_ratio,
        group_split=args.group_split,
        group_regex=args.group_regex,
        cv_folds=args.cv_folds,
        cv_fold=args.cv_fold,
        cv_val_fraction=args.cv_val_fraction,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        early_stopping=args.early_stopping,
        image_size=args.image_size,
        num_workers=args.num_workers,
        print_summary=not args.no_summary,
        gate_warmup_epochs=args.gate_warmup_epochs,
        gate_temperature=args.gate_temperature,
        mowe_router_context_enabled=args.mowe_router_context_enabled,
        mowe_router_context_reduction=args.mowe_router_context_reduction,
        mowe_router_context_scale=args.mowe_router_context_scale,
        gate_balance_weight=args.gate_balance_weight,
        fixed_experts=args.fixed_experts,
        wavelet=args.wavelet,
        use_detail_adapter=args.use_detail_adapter,
        progress_mode=args.progress_mode,
        run_tag=args.run_tag,
    )
