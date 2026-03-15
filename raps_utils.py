"""
Utilities for RAPS conformal prediction.
Modified from conformal_classification/utils.py to support arbitrary num_classes.
"""

import numpy as np
import torch
import torch.nn as nn
import time
from tqdm import tqdm

# Device selection
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def sort_sum(scores):
    I = scores.argsort(axis=1)[:,::-1]
    ordered = np.sort(scores,axis=1)[:,::-1]
    cumsum = np.cumsum(ordered,axis=1) 
    return I, ordered, cumsum


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


def validate(val_loader, model, print_bool, num_classes=3):
    """Validate with RAPS conformal model."""
    with torch.no_grad():
        batch_time = AverageMeter('batch_time')
        top1 = AverageMeter('top1')
        topk = AverageMeter('topk')  # top-k où k = min(5, num_classes)
        coverage = AverageMeter('RAPS coverage')
        size = AverageMeter('RAPS size')
        
        # switch to evaluate mode
        model.eval()
        end = time.time()
        N = 0
        
        k = min(5, num_classes)  # Pour 3 classes, top-k = top-3
        
        for i, (x, target) in enumerate(val_loader):
            target = target.to(device)
            # compute output
            output, S = model(x.to(device))
            # measure accuracy and record loss
            prec1, preck = accuracy(output, target, topk=(1, k))
            cvg, sz = coverage_size(S, target)

            # Update meters
            top1.update(prec1.item()/100.0, n=x.shape[0])
            topk.update(preck.item()/100.0, n=x.shape[0])
            coverage.update(cvg, n=x.shape[0])
            size.update(sz, n=x.shape[0])

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()
            N = N + x.shape[0]
            if print_bool:
                print(f'\rN: {N} | Time: {batch_time.val:.3f} ({batch_time.avg:.3f}) | Cvg@1: {top1.val:.3f} ({top1.avg:.3f}) | Cvg@RAPS: {coverage.val:.3f} ({coverage.avg:.3f}) | Size@RAPS: {size.val:.3f} ({size.avg:.3f})', end='')
    
    if print_bool:
        print('')  # Endline

    return top1.avg, topk.avg, coverage.avg, size.avg 


def coverage_size(S, targets):
    covered = 0
    size = 0
    for i in range(targets.shape[0]):
        if (targets[i].item() in S[i]):
            covered += 1
        size = size + S[i].shape[0]
    return float(covered)/targets.shape[0], size/targets.shape[0]


def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    maxk = min(max(topk), output.shape[1])  # Ne pas dépasser le nombre de classes
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        k = min(k, output.shape[1])  # Sécurité
        correct_k = correct[:k].float().sum()
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


def get_logits_targets(model, loader, num_classes):
    """
    Compute logits and targets from a model and loader.
    Modified to accept num_classes as required parameter.
    """
    logits = torch.zeros((len(loader.dataset), num_classes))
    labels = torch.zeros((len(loader.dataset),))
    i = 0
    print(f'Computing logits for model (only happens once). num_classes={num_classes}')
    
    with torch.no_grad():
        for x, targets in tqdm(loader):
            x = x.to(device)
            batch_logits = model(x).detach().cpu()
            logits[i:(i+x.shape[0]), :] = batch_logits
            labels[i:(i+x.shape[0])] = targets.cpu()
            i = i + x.shape[0]
    
    # Construct the dataset
    dataset_logits = torch.utils.data.TensorDataset(logits, labels.long()) 
    return dataset_logits
