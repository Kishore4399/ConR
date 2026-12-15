# Copyright (c) 2023-present, Royal Bank of Canada.
# Copyright (c) 2021-present, Yuzhe Yang
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
########################################################################################
# Code is based on the LDS and FDS (https://arxiv.org/pdf/2102.09554.pdf) implementation
# from https://github.com/YyzHarry/imbalanced-regression/tree/main/imdb-wiki-dir
# by Yuzhe Yang et al.
########################################################################################
#
# Multi-GPU version (DistributedDataParallel).
#
# The original code used nn.DataParallel(device_ids=[0,1,2,3]) on ONE node with 4 GPUs,
# where --batch_size is the GLOBAL batch split over the GPUs. This version reproduces that
# setting with DDP, so it also works when the 4 GPUs are on 4 different nodes
# (1 GPU per node), and it still runs on a single GPU with plain `python train.py ...`.
#
#   * --batch_size stays the GLOBAL batch size (64 in the paper); each GPU gets
#     batch_size / world_size samples (16 with 4 GPUs), same as DataParallel.
#   * BatchNorm statistics are per GPU (16 samples), same as DataParallel.
#   * The ConR loss is computed on features gathered from ALL GPUs (the full global batch),
#     same as DataParallel, which gathered the outputs on GPU 0 before computing the loss.
#   * Validation / test / checkpointing run on rank 0 only. Checkpoints keep the
#     "module." prefix, so they are interchangeable with checkpoints of the original code.
#
# Launch:
#   single GPU : python train.py --batch_size 64 ...
#   SLURM      : srun python train.py ...        (see slurm.sh; reads SLURM_PROCID etc.)
#   torchrun   : torchrun --nproc_per_node=4 train.py ...
########################################################################################

import time
import argparse
import logging
import pandas as pd
from tqdm import tqdm
from scipy.stats import gmean
from collections import defaultdict, OrderedDict
import datetime

import torch.nn as nn
import torch.distributed as dist
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

from loss import *
from utils import *
from resnet import resnet50
from datasets import IMDBWIKI

import os
os.environ["KMP_WARNINGS"] = "FALSE"

from ranksim import batchwise_ranking_regularizer

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
# imbalanced related
# LDS
parser.add_argument('--lds', action='store_true', default=False, help='whether to enable LDS')
parser.add_argument('--lds_kernel', type=str, default='gaussian',
                    choices=['gaussian', 'triang', 'laplace'], help='LDS kernel type')
parser.add_argument('--lds_ks', type=int, default=5, help='LDS kernel size: should be odd number')
parser.add_argument('--lds_sigma', type=float, default=1, help='LDS gaussian/laplace kernel sigma')
# FDS
parser.add_argument('--fds', action='store_true', default=False, help='whether to enable FDS')
parser.add_argument('--fds_kernel', type=str, default='gaussian',
                    choices=['gaussian', 'triang', 'laplace'], help='FDS kernel type')
parser.add_argument('--fds_ks', type=int, default=5, help='FDS kernel size: should be odd number')
parser.add_argument('--fds_sigma', type=float, default=1, help='FDS gaussian/laplace kernel sigma')
parser.add_argument('--start_update', type=int, default=0, help='which epoch to start FDS updating')
parser.add_argument('--start_smooth', type=int, default=1, help='which epoch to start using FDS to smooth features')
parser.add_argument('--bucket_num', type=int, default=100, help='maximum bucket considered for FDS')
parser.add_argument('--bucket_start', type=int, default=0, choices=[0, 3],
                    help='minimum(starting) bucket for FDS, 0 for IMDBWIKI, 3 for AgeDB')
parser.add_argument('--fds_mmt', type=float, default=0.9, help='FDS momentum')

# re-weighting: SQRT_INV / INV
parser.add_argument('--reweight', type=str, default='none', choices=['none', 'sqrt_inv', 'inverse'], help='cost-sensitive reweighting scheme')
# two-stage training: RRT
parser.add_argument('--retrain_fc', action='store_true', default=False, help='whether to retrain last regression layer (regressor)')

# batchwise ranking regularizer
parser.add_argument('--regularization_weight', type=float, default=0, help='weight of the regularization term')
parser.add_argument('--interpolation_lambda', type=float, default=1.0, help='interpolation strength')

# training/optimization related
parser.add_argument('--dataset', type=str, default='imdb_wiki', choices=['imdb_wiki', 'agedb'], help='dataset name')
parser.add_argument('--data_dir', type=str, default='/shared-data/imdb-wiki-dir/', help='data directory')
parser.add_argument('--model', type=str, default='resnet50', help='model name')
parser.add_argument('--store_root', type=str, default='checkpoint', help='root path for storing checkpoints, logs')
parser.add_argument('--store_name', type=str, default='', help='experiment store name')
parser.add_argument('--gpu', type=int, default=None, help='(unused, kept for compatibility; device is chosen per process)')
parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'sgd'], help='optimizer type')
parser.add_argument('--loss', type=str, default='l1', choices=['mse', 'l1', 'focal_l1', 'focal_mse', 'huber'], help='training loss type')
parser.add_argument('--lr', type=float, default=2.5e-4, help='initial learning rate')
parser.add_argument('--epoch', type=int, default=90, help='number of epochs to train')
parser.add_argument('--momentum', type=float, default=0.9, help='optimizer momentum')
parser.add_argument('--weight_decay', type=float, default=1e-4, help='optimizer weight decay')
parser.add_argument('--schedule', type=int, nargs='*', default=[60, 80], help='lr schedule (when to drop lr by 10x)')
parser.add_argument('--batch_size', type=int, default=64, help='GLOBAL batch size (summed over all GPUs)')
parser.add_argument('--print_freq', type=int, default=10, help='logging frequency')
parser.add_argument('--img_size', type=int, default=224, help='image size used in training')
parser.add_argument('--workers', type=int, default=32, help='number of data loading workers PER GPU process')


# checkpoints
parser.add_argument('--resume', type=str, default='', help='checkpoint file path to resume training')
parser.add_argument('--pretrained', type=str, default='', help='checkpoint file path to load backbone weights')
parser.add_argument('--evaluate', action='store_true', help='evaluate only flag')

# ConR
parser.add_argument('--conr', action='store_true', default=False, help='whether to enable conr')
parser.add_argument('-w', type=float, default=1, help='similarity window for conR loss')
parser.add_argument('--beta', type=float, default=4, help='conR loss coeff')
parser.add_argument('-t', type=float, default=.2, help='temperature (paper: 0.2)')
parser.add_argument('-e', type=float, default=0.01, help="coeff for eta in ConR")

parser.set_defaults(augment=True)
args, unknown = parser.parse_known_args()

args.start_epoch, args.best_loss = 0, 1e5


########################################################################################
# Distributed setup
########################################################################################
def _env_int(*names, default=None):
    for n in names:
        if n in os.environ:
            return int(os.environ[n])
    return default


def setup_distributed():
    """Works with torchrun (RANK/WORLD_SIZE/LOCAL_RANK), with `srun python train.py`
    (SLURM_PROCID/SLURM_NTASKS/SLURM_LOCALID), and with plain `python train.py` (1 process)."""
    world_size = _env_int('WORLD_SIZE', 'SLURM_NTASKS', default=1)
    rank = _env_int('RANK', 'SLURM_PROCID', default=0)
    local_rank = _env_int('LOCAL_RANK', 'SLURM_LOCALID', default=0)

    if torch.cuda.is_available():
        # If each task only sees its own GPU, device_count() == 1 and this gives 0.
        device = torch.device('cuda', local_rank % torch.cuda.device_count())
        torch.cuda.set_device(device)
    else:
        device = torch.device('cpu')

    if world_size > 1:
        os.environ.setdefault('MASTER_ADDR', 'localhost')
        os.environ.setdefault('MASTER_PORT', '29500')
        dist.init_process_group(backend='nccl' if device.type == 'cuda' else 'gloo',
                                init_method='env://', rank=rank, world_size=world_size,
                                timeout=datetime.timedelta(hours=2))
    return rank, world_size, device


args.rank, args.world_size, args.device = setup_distributed()
args.distributed = args.world_size > 1
args.is_main = args.rank == 0
device = args.device


def barrier():
    if args.distributed:
        dist.barrier()


assert args.batch_size % args.world_size == 0, \
    f"--batch_size ({args.batch_size}) must be divisible by the number of GPUs ({args.world_size})"
args.batch_size_per_gpu = args.batch_size // args.world_size


########################################################################################
# Store name (built on rank 0 and broadcast, so all processes use the same folder)
########################################################################################
if len(args.store_name):
    args.store_name = f'_{args.store_name}'
if not args.lds and args.reweight != 'none':
    args.store_name += f'_{args.reweight}'

if args.conr:
    args.store_name += f'_ConR_{args.beta}_w={args.w}'

if args.lds:
    args.store_name += f'_lds'
if args.fds:
    args.store_name += f'_fds'
if args.retrain_fc:
    args.store_name += f'_RRT'
if args.regularization_weight > 0:
    args.store_name += f'_reg'

args.store_name = f"{args.store_name}_{args.lr}_{args.batch_size}"

timestamp = str(datetime.datetime.now())
timestamp = '-'.join(timestamp.split(' '))
args.store_name = args.store_name + '_' + timestamp

if args.distributed:
    _obj = [args.store_name]
    dist.broadcast_object_list(_obj, src=0)
    args.store_name = _obj[0]

if args.is_main:
    prepare_folders(args)
barrier()

logging.root.handlers = []
if args.is_main:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(args.store_root, args.store_name, 'training.log')),
            logging.StreamHandler()
        ])
else:
    # other ranks only report warnings / errors
    logging.basicConfig(level=logging.WARNING, format=f"%(asctime)s | rank {args.rank} | %(message)s",
                        handlers=[logging.StreamHandler()])
print = logging.info
print(f"Args: {args}")
print(f"Store name: {args.store_name}")
print(f"World size: {args.world_size} | global batch: {args.batch_size} | per-GPU batch: {args.batch_size_per_gpu}")


########################################################################################
# Helpers
########################################################################################
class TwoViewModel(nn.Module):
    """Runs the two forward passes of the original train loop inside ONE forward call, so
    that DDP sees exactly one forward per backward. The two passes are kept separate (not
    concatenated) so BatchNorm and FDS behave exactly as in the original code."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, inputs, imgs_c, targets, targets_c, epoch):
        outputs_c, features_c = self.net(imgs_c, targets=targets_c, epoch=epoch, reg=False)
        outputs, features = self.net(inputs, targets, epoch)
        return outputs, features, outputs_c, features_c


def gather_with_grad(x):
    """Concatenate `x` from all ranks along dim 0. The local chunk keeps its autograd graph,
    the chunks from other ranks are constants. Each rank only back-propagates into its own
    chunk, so the loss built from the gathered tensor has to be multiplied by world_size
    (DDP averages gradients over ranks) to get the exact gradient of the global loss."""
    if not args.distributed:
        return x
    chunks = [torch.zeros_like(x) for _ in range(args.world_size)]
    dist.all_gather(chunks, x.detach().contiguous())
    chunks[args.rank] = x
    return torch.cat(chunks, dim=0)


def gather_no_grad(x):
    if not args.distributed:
        return x
    chunks = [torch.zeros_like(x) for _ in range(args.world_size)]
    dist.all_gather(chunks, x.contiguous())
    return torch.cat(chunks, dim=0)


def net_state_dict(net):
    # keep the 'module.' prefix of the original DataParallel checkpoints
    return OrderedDict(('module.' + k, v) for k, v in net.state_dict().items())


def strip_module(state_dict):
    return OrderedDict((k[len('module.'):] if k.startswith('module.') else k, v)
                       for k, v in state_dict.items())


def main():
    # Data
    print('=====> Preparing data...')
    print(f"File (.csv): {args.dataset}.csv")
    df = pd.read_csv(os.path.join(args.data_dir, f"{args.dataset}.csv"))
    df_train, df_val, df_test = df[df['split'] == 'train'], df[df['split'] == 'val'], df[df['split'] == 'test']
    train_labels = df_train['age']

    train_dataset = IMDBWIKI(data_dir=args.data_dir, df=df_train, img_size=args.img_size, split='train',
                             reweight=args.reweight, lds=args.lds, lds_kernel=args.lds_kernel, lds_ks=args.lds_ks, lds_sigma=args.lds_sigma)
    val_dataset = IMDBWIKI(data_dir=args.data_dir, df=df_val, img_size=args.img_size, split='val')
    test_dataset = IMDBWIKI(data_dir=args.data_dir, df=df_test, img_size=args.img_size, split='test')

    # Each process reads a different 1/world_size shard of the training set.
    train_sampler = DistributedSampler(train_dataset, num_replicas=args.world_size, rank=args.rank,
                                       shuffle=True, drop_last=False) if args.distributed else None
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size_per_gpu,
                              shuffle=(train_sampler is None), sampler=train_sampler,
                              num_workers=args.workers, pin_memory=True,
                              drop_last=args.distributed,  # equal number of steps on every rank
                              persistent_workers=args.workers > 0)
    # val / test only run on rank 0
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=True, drop_last=False)
    print(f"Training data size: {len(train_dataset)}")
    print(f"Validation data size: {len(val_dataset)}")
    print(f"Test data size: {len(test_dataset)}")

    # Model
    print('=====> Building model...')
    net = resnet50(fds=args.fds, bucket_num=args.bucket_num, bucket_start=args.bucket_start,
                   start_update=args.start_update, start_smooth=args.start_smooth,
                   kernel=args.fds_kernel, ks=args.fds_ks, sigma=args.fds_sigma, momentum=args.fds_mmt,
                   return_features=(args.regularization_weight > 0)).to(device)

    # evaluate only
    if args.evaluate:
        assert args.resume, 'Specify a trained model using [args.resume]'
        if args.is_main:
            checkpoint = torch.load(args.resume, map_location=device)
            net.load_state_dict(strip_module(checkpoint['state_dict']), strict=False)
            print(f"===> Checkpoint '{args.resume}' loaded (epoch [{checkpoint['epoch']}]), testing...")
            validate(test_loader, net, train_labels=train_labels, prefix='Test')
        barrier()
        return

    if args.retrain_fc:
        assert args.reweight != 'none' and args.pretrained
        print('===> Retrain last regression layer only!')
        for name, param in net.named_parameters():
            if 'fc' not in name and 'linear' not in name:
                param.requires_grad = False

    # Loss and optimizer
    if not args.retrain_fc:
        optimizer = torch.optim.Adam(net.parameters(), lr=args.lr) if args.optimizer == 'adam' else \
            torch.optim.SGD(net.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    else:
        # optimize only the last linear layer
        parameters = list(filter(lambda p: p.requires_grad, net.parameters()))
        names = list(filter(lambda k: k is not None, [k if v.requires_grad else None for k, v in net.named_parameters()]))
        assert 1 <= len(parameters) <= 2  # fc.weight, fc.bias
        print(f'===> Only optimize parameters: {names}')
        optimizer = torch.optim.Adam(parameters, lr=args.lr) if args.optimizer == 'adam' else \
            torch.optim.SGD(parameters, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)

    if args.pretrained:
        checkpoint = torch.load(args.pretrained, map_location="cpu")
        new_state_dict = OrderedDict()
        for k, v in strip_module(checkpoint['state_dict']).items():
            if 'linear' not in k and 'fc' not in k:
                new_state_dict[k] = v
        net.load_state_dict(new_state_dict, strict=False)
        print(f'===> Pretrained weights found in total: [{len(list(new_state_dict.keys()))}]')
        print(f'===> Pre-trained model loaded: {args.pretrained}')

    if args.resume:
        if os.path.isfile(args.resume):
            print(f"===> Loading checkpoint '{args.resume}'")
            checkpoint = torch.load(args.resume, map_location=device)
            args.start_epoch = checkpoint['epoch']
            args.best_loss = checkpoint['best_loss']
            net.load_state_dict(strip_module(checkpoint['state_dict']))
            optimizer.load_state_dict(checkpoint['optimizer'])
            print(f"===> Loaded checkpoint '{args.resume}' (Epoch [{checkpoint['epoch']}])")
        else:
            print(f"===> No checkpoint found at '{args.resume}'")

    # Wrap AFTER loading weights: DDP broadcasts rank 0's parameters/buffers to all ranks.
    model = TwoViewModel(net)
    if args.distributed:
        model = DDP(model, device_ids=[device.index] if device.type == 'cuda' else None)

    cudnn.benchmark = True

    for epoch in range(args.start_epoch, args.epoch):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)  # different shuffling every epoch
        adjust_learning_rate(optimizer, epoch, args)
        train_loss, l_c = train(train_loader, model, net, optimizer, epoch)

        if args.is_main:
            val_loss_mse, val_loss_l1, val_loss_gmean, v_shot_dict = validate(val_loader, net, train_labels=train_labels)

            loss_metric = val_loss_mse if args.loss == 'mse' else val_loss_l1
            is_best = loss_metric < args.best_loss
            args.best_loss = min(loss_metric, args.best_loss)

            print(f"Best {'L1' if 'l1' in args.loss else 'MSE'} Loss: {args.best_loss:.3f}")
            save_checkpoint(args, {
                'epoch': epoch + 1,
                'model': args.model,
                'best_loss': args.best_loss,
                'state_dict': net_state_dict(net),
                'optimizer': optimizer.state_dict(),
            }, is_best)
            print(f"Epoch #{epoch}: Train loss [{train_loss:.4f}]; "
                  f"Val loss: MSE [{val_loss_mse:.4f}], L1 [{val_loss_l1:.4f}], G-Mean [{val_loss_gmean:.4f}]")
        barrier()  # other ranks wait for validation / checkpointing on rank 0

    # test with best checkpoint
    if args.is_main:
        print("=" * 120)
        print("Test best model on testset...")
        checkpoint = torch.load(f"{args.store_root}/{args.store_name}/ckpt.best.pth.tar", map_location=device)
        net.load_state_dict(strip_module(checkpoint['state_dict']))
        print(f"Loaded best model, epoch {checkpoint['epoch']}, best val loss {checkpoint['best_loss']:.4f}")
        test_loss_mse, test_loss_l1, test_loss_gmean, _ = validate(test_loader, net, train_labels=train_labels, prefix='Test')
        print(f"Test loss: MSE [{test_loss_mse:.4f}], L1 [{test_loss_l1:.4f}], G-Mean [{test_loss_gmean:.4f}]\nDone")
    barrier()


def train(train_loader, model, net, optimizer, epoch):
    batch_time = AverageMeter('Time', ':6.2f')
    data_time = AverageMeter('Data', ':6.4f')
    losses = AverageMeter(f'Loss ({args.loss.upper()})', ':.3f')

    if args.conr:
        loss_c = AverageMeter("Loss(ConR)", ":.3f")
        progress = ProgressMeter(
            len(train_loader),
            [batch_time, data_time, losses,loss_c],
            prefix="Epoch: [{}]".format(epoch)
        )
    else:
        progress = ProgressMeter(
            len(train_loader),
            [batch_time, data_time, losses],
            prefix="Epoch: [{}]".format(epoch)
        )

    model.train()
    end = time.time()
    l_c = torch.zeros(())  # stays 0 when --conr is off (the original code crashed here)

    for idx, (inputs, imgs_c, targets, weights) in enumerate(train_loader):
        data_time.update(time.time() - end)
        inputs, targets, weights = \
            inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True), weights.to(device, non_blocking=True)

        imgs_c = torch.cat((imgs_c[0].to(device, non_blocking=True), imgs_c[1].to(device, non_blocking=True)), dim=0)
        targets_c = torch.cat(( targets,  targets), dim=0)
        weights_c = torch.cat(( weights,  weights), dim=0)

        outputs, features, outputs_c, features_c = model(inputs, imgs_c, targets, targets_c, epoch)

        # local supervised loss: DDP averages the gradients over ranks -> mean over the global batch
        loss = globals()[f"weighted_{args.loss}_loss"](outputs, targets, weights)

        if args.conr:
            # ConR on the GLOBAL batch (all GPUs), like DataParallel which gathered features on GPU 0
            g_features_c = gather_with_grad(features_c)
            g_targets_c = gather_no_grad(targets_c)
            g_preds_c = gather_no_grad(outputs_c.detach())
            g_weights_c = gather_no_grad(weights_c)
            l_c = ConR(g_features_c, g_targets_c, g_preds_c, w=args.w, weights=g_weights_c, t=args.t, e=args.e)
            loss_c.update(l_c.item(), inputs.size(0))

        if args.regularization_weight > 0:
            # RankSim samples randomly, so it stays per GPU (not gathered)
            loss = loss + (args.regularization_weight * batchwise_ranking_regularizer(features, targets,
                args.interpolation_lambda))

        # Logged loss = sup + beta * ConR (same quantity the original code logged)
        logged_loss = loss + args.beta * l_c if args.conr else loss
        assert not (np.isnan(logged_loss.item()) or logged_loss.item() > 1e6), f"Loss explosion: {logged_loss.item()}"
        losses.update(logged_loss.item(), inputs.size(0))

        if args.conr:
            # ConR is added ONCE with weight beta (paper: beta = 4). The original code added it
            # twice (effective weight 2*beta = 8), which does not match the paper.
            # The factor world_size compensates for DDP gradient averaging, because each rank
            # only back-propagates into its own chunk of the gathered features (see gather_with_grad).
            loss = loss + args.world_size * (args.beta * l_c)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()
        if idx % args.print_freq == 0:
            progress.display(idx)

    if args.fds and epoch >= args.start_update:
        print(f"Create Epoch [{epoch}] features of all training data...")
        encodings, labels = [], []
        with torch.no_grad():
            for (inputs, _, targets, _) in tqdm(train_loader, disable=not args.is_main):
                inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
                outputs, feature = net(inputs, targets, epoch)
                encodings.append(feature.data.squeeze())
                labels.append(targets.data.squeeze())

        # every rank saw a different shard -> gather all features so every rank updates FDS identically
        encodings, labels = gather_no_grad(torch.cat(encodings, 0)), gather_no_grad(torch.cat(labels, 0))
        net.FDS.update_last_epoch_stats(epoch)
        net.FDS.update_running_stats(encodings, labels, epoch)

    return losses.avg, l_c


def validate(val_loader, model, train_labels=None, prefix='Val'):
    batch_time = AverageMeter('Time', ':6.3f')
    losses_mse = AverageMeter('Loss (MSE)', ':.3f')
    losses_l1 = AverageMeter('Loss (L1)', ':.3f')
    progress = ProgressMeter(
        len(val_loader),
        [batch_time, losses_mse, losses_l1],
        prefix=f'{prefix}: '
    )

    criterion_mse = nn.MSELoss()
    criterion_l1 = nn.L1Loss()
    criterion_gmean = nn.L1Loss(reduction='none')

    model.eval()
    losses_all = []
    preds, labels = [], []
    with torch.no_grad():
        end = time.time()

        for idx, (inputs,targets) in enumerate(val_loader):
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            outputs,_ = model(inputs)

            preds.extend(outputs.data.cpu().numpy())
            labels.extend(targets.data.cpu().numpy())

            loss_mse = criterion_mse(outputs, targets)
            loss_l1 = criterion_l1(outputs, targets)
            loss_all = criterion_gmean(outputs, targets) + 1e-10
            losses_all.extend(loss_all.cpu().numpy())

            losses_mse.update(loss_mse.item(), inputs.size(0))
            losses_l1.update(loss_l1.item(), inputs.size(0))

            batch_time.update(time.time() - end)
            end = time.time()
            if idx % args.print_freq == 0:
                progress.display(idx)

        shot_dict = shot_metrics(np.hstack(preds), np.hstack(labels), train_labels)
        loss_gmean = gmean(np.hstack(losses_all), axis=None).astype(float)
        print(f" * Overall: MSE {losses_mse.avg:.3f}\tL1 {losses_l1.avg:.3f}\tG-Mean {loss_gmean:.3f}")
        print(f" * Many: MSE {shot_dict['many']['mse']:.3f}\t"
              f"L1 {shot_dict['many']['l1']:.3f}\tG-Mean {shot_dict['many']['gmean']:.3f}")
        print(f" * Median: MSE {shot_dict['median']['mse']:.3f}\t"
              f"L1 {shot_dict['median']['l1']:.3f}\tG-Mean {shot_dict['median']['gmean']:.3f}")
        print(f" * Low: MSE {shot_dict['low']['mse']:.3f}\t"
              f"L1 {shot_dict['low']['l1']:.3f}\tG-Mean {shot_dict['low']['gmean']:.3f}")

    return losses_mse.avg, losses_l1.avg, loss_gmean,shot_dict


def shot_metrics(preds, labels, train_labels, many_shot_thr=100, low_shot_thr=20):
    train_labels = np.array(train_labels).astype(int)

    if isinstance(preds, torch.Tensor):
        preds = preds.detach().cpu().numpy()
        labels = labels.detach().cpu().numpy()
    elif isinstance(preds, np.ndarray):
        pass
    else:
        raise TypeError(f'Type ({type(preds)}) of predictions not supported')

    train_class_count, test_class_count = [], []
    mse_per_class, l1_per_class, l1_all_per_class = [], [], []
    for l in np.unique(labels):
        train_class_count.append(len(train_labels[train_labels == l]))
        test_class_count.append(len(labels[labels == l]))
        mse_per_class.append(np.sum((preds[labels == l] - labels[labels == l]) ** 2))
        l1_per_class.append(np.sum(np.abs(preds[labels == l] - labels[labels == l])))
        l1_all_per_class.append(np.abs(preds[labels == l] - labels[labels == l]))

    many_shot_mse, median_shot_mse, low_shot_mse = [], [], []
    many_shot_l1, median_shot_l1, low_shot_l1 = [], [], []
    many_shot_gmean, median_shot_gmean, low_shot_gmean = [], [], []
    many_shot_cnt, median_shot_cnt, low_shot_cnt = [], [], []

    for i in range(len(train_class_count)):
        if train_class_count[i] > many_shot_thr:
            many_shot_mse.append(mse_per_class[i])
            many_shot_l1.append(l1_per_class[i])
            many_shot_gmean += list(l1_all_per_class[i])
            many_shot_cnt.append(test_class_count[i])
        elif train_class_count[i] < low_shot_thr:
            low_shot_mse.append(mse_per_class[i])
            low_shot_l1.append(l1_per_class[i])
            low_shot_gmean += list(l1_all_per_class[i])
            low_shot_cnt.append(test_class_count[i])
        else:
            median_shot_mse.append(mse_per_class[i])
            median_shot_l1.append(l1_per_class[i])
            median_shot_gmean += list(l1_all_per_class[i])
            median_shot_cnt.append(test_class_count[i])

    shot_dict = defaultdict(dict)
    shot_dict['many']['mse'] = np.sum(many_shot_mse) / np.sum(many_shot_cnt)
    shot_dict['many']['l1'] = np.sum(many_shot_l1) / np.sum(many_shot_cnt)
    shot_dict['many']['gmean'] = gmean(np.hstack(many_shot_gmean), axis=None).astype(float)
    shot_dict['median']['mse'] = np.sum(median_shot_mse) / np.sum(median_shot_cnt)
    shot_dict['median']['l1'] = np.sum(median_shot_l1) / np.sum(median_shot_cnt)
    shot_dict['median']['gmean'] = gmean(np.hstack(median_shot_gmean), axis=None).astype(float)
    shot_dict['low']['mse'] = np.sum(low_shot_mse) / np.sum(low_shot_cnt)
    shot_dict['low']['l1'] = np.sum(low_shot_l1) / np.sum(low_shot_cnt)
    shot_dict['low']['gmean'] = gmean(np.hstack(low_shot_gmean), axis=None).astype(float)

    return shot_dict


if __name__ == '__main__':
    try:
        main()
    finally:
        if args.distributed and dist.is_initialized():
            dist.destroy_process_group()
