import logging
import os
import torch
from torch.utils.tensorboard import SummaryWriter
from utils import set_model_config, \
    set_dataset, set_models, set_parser, \
    set_seed
from eval import eval_model
from trainer_scomatch import train_scomatch 

from trainer_ours import train_ours

logger = logging.getLogger(__name__)


def main():
    args = set_parser()
    global best_acc
    global best_acc_val

    if args.local_rank == -1:
        device = torch.device('cuda', args.gpu_id)
        args.world_size = 1
        args.n_gpu = torch.cuda.device_count()
    else:
        torch.cuda.set_device(args.local_rank)
        device = torch.device('cuda', args.local_rank)
        torch.distributed.init_process_group(backend='nccl')
        args.world_size = torch.distributed.get_world_size()
        args.n_gpu = 1
    args.device = device
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO if args.local_rank in [-1, 0] else logging.WARN)
    logger.warning(
        f"Process rank: {args.local_rank}, "
        f"device: {args.device}, "
        f"n_gpu: {args.n_gpu}, "
        f"distributed training: {bool(args.local_rank != -1)}, "
        f"16-bits training: {args.amp}",)
    logger.info(dict(args._get_kwargs()))
    if args.seed is not None:
        set_seed(args)
    if args.local_rank in [-1, 0]:
        os.makedirs(args.out, exist_ok=True)
        args.writer = SummaryWriter(args.out)
    set_model_config(args)

    if args.local_rank not in [-1, 0]:
        torch.distributed.barrier()

    labeled_trainloader, unlabeled_dataset, test_loader, val_loader, ood_loaders \
        = set_dataset(args)


    model, optimizer, scheduler = set_models(args)

    if args.use_ema:
        from models.ema import ModelEMA
        ema_model = ModelEMA(args, model, args.ema_decay)


    # === 加载模型权重 ===
    # checkpoint_path = '/data/wfq/SCO/logs/cifar100/scomatch_cifar100_25/model_best.pth.tar'
    checkpoint_path = '/data/wfq/SCO/logs/cifar100/harmful_sample_selective_hardlabel_cifar100_25/model_best.pth.tar'
    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # 加载主模型
    model.load_state_dict(checkpoint['state_dict'])

    # 加载 EMA 模型（如果启用）
    if args.use_ema and 'ema_state_dict' in checkpoint and checkpoint['ema_state_dict'] is not None:
        ema_model.ema.load_state_dict(checkpoint['ema_state_dict'])

    print("Checkpoint loaded successfully.")


    eval_model(args, labeled_trainloader, unlabeled_dataset, test_loader, val_loader, ood_loaders, model, ema_model)


if __name__ == '__main__':
    main()
