"""
RAPS Conformal Prediction for arbitrary number of classes.
Modified from conformal_classification/conformal.py to support num_classes != 1000.
"""

import numpy as np
from scipy.special import softmax
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as tdata
import pandas as pd
from tqdm import tqdm

from raps_utils import validate, get_logits_targets, sort_sum

# Device-aware operations
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class ConformalModel(nn.Module):
    """
    Conformalize a model with a calibration set using RAPS.
    Modified to support arbitrary num_classes.
    """
    def __init__(self, model, calib_loader, alpha, num_classes, kreg=None, lamda=None, 
                 randomized=True, allow_zero_sets=False, pct_paramtune=0.3, 
                 batch_size=32, lamda_criterion='size'):
        super(ConformalModel, self).__init__()
        self.model = model 
        self.alpha = alpha
        self.num_classes = num_classes
        self.T = torch.tensor([1.3], device=device)  # initialize
        
        # Platt scaling
        self.T, calib_logits = platt(self, calib_loader, num_classes)
        
        self.randomized = randomized
        self.allow_zero_sets = allow_zero_sets

        if kreg is None or lamda is None:
            kreg, lamda, calib_logits = pick_parameters(
                model, calib_logits, alpha, kreg, lamda, 
                randomized, allow_zero_sets, pct_paramtune, 
                batch_size, lamda_criterion
            )

        self.kreg = kreg
        self.lamda = lamda
        self.penalties = np.zeros((1, self.num_classes))
        self.penalties[:, kreg:] += lamda 

        calib_loader = tdata.DataLoader(calib_logits, batch_size=batch_size, shuffle=False, pin_memory=True)

        self.Qhat = conformal_calibration_logits(self, calib_loader)

    def forward(self, *args, randomized=None, allow_zero_sets=None, **kwargs):
        if randomized is None:
            randomized = self.randomized
        if allow_zero_sets is None:
            allow_zero_sets = self.allow_zero_sets
            
        logits = self.model(*args, **kwargs)
        
        with torch.no_grad():
            logits_numpy = logits.detach().cpu().numpy()
            scores = softmax(logits_numpy / self.T.item(), axis=1)

            I, ordered, cumsum = sort_sum(scores)

            S = gcq(scores, self.Qhat, I=I, ordered=ordered, cumsum=cumsum, 
                   penalties=self.penalties, randomized=randomized, 
                   allow_zero_sets=allow_zero_sets)

        return logits, S


def platt(cmodel, calib_loader, num_classes, max_iters=10, lr=0.01, epsilon=0.01):
    """Temperature scaling (Platt scaling) - modified to use num_classes."""
    print("Begin Platt scaling.")
    # Save logits so don't need to double compute them
    logits_dataset = get_logits_targets(cmodel.model, calib_loader, num_classes=num_classes)
    logits_loader = torch.utils.data.DataLoader(
        logits_dataset, batch_size=calib_loader.batch_size, 
        shuffle=False, pin_memory=True
    )

    T = platt_logits(cmodel, logits_loader, max_iters=max_iters, lr=lr, epsilon=epsilon)

    print(f"Optimal T={T.item()}")
    return T, logits_dataset 


def platt_logits(cmodel, calib_loader, max_iters=10, lr=0.01, epsilon=0.01):
    """Optimize temperature on logits."""
    nll_criterion = nn.CrossEntropyLoss().to(device)
    T = nn.Parameter(torch.tensor([1.3], device=device))
    optimizer = optim.SGD([T], lr=lr)
    
    for _ in range(max_iters):
        T_old = T.item()
        for x, targets in calib_loader:
            optimizer.zero_grad()
            x = x.to(device)
            x = x.requires_grad_(True)
            out = x / T
            loss = nll_criterion(out, targets.long().to(device))
            loss.backward()
            optimizer.step()
        if abs(T_old - T.item()) < epsilon:
            break
    return T 


def conformal_calibration_logits(cmodel, calib_loader):
    """Calibration on precomputed logits."""
    with torch.no_grad():
        E = np.array([])
        for logits, targets in calib_loader:
            logits = logits.detach().cpu().numpy()
            scores = softmax(logits / cmodel.T.item(), axis=1)

            I, ordered, cumsum = sort_sum(scores)

            E = np.concatenate((E, giq(
                scores, targets, I=I, ordered=ordered, cumsum=cumsum,
                penalties=cmodel.penalties, randomized=True, allow_zero_sets=True
            )))
            
        Qhat = np.quantile(E, 1 - cmodel.alpha, interpolation='higher')
        return Qhat 


# ============================================================
# CORE CONFORMAL INFERENCE FUNCTIONS
# ============================================================

def gcq(scores, tau, I, ordered, cumsum, penalties, randomized, allow_zero_sets):
    """Generalized conditional quantile function."""
    penalties_cumsum = np.cumsum(penalties, axis=1)
    sizes_base = ((cumsum + penalties_cumsum) <= tau).sum(axis=1) + 1
    sizes_base = np.minimum(sizes_base, scores.shape[1])

    if randomized:
        V = np.zeros(sizes_base.shape)
        for i in range(sizes_base.shape[0]):
            V[i] = 1 / ordered[i, sizes_base[i]-1] * \
                    (tau - (cumsum[i, sizes_base[i]-1] - ordered[i, sizes_base[i]-1]) - penalties_cumsum[0, sizes_base[i]-1])

        sizes = sizes_base - (np.random.random(V.shape) >= V).astype(int)
    else:
        sizes = sizes_base

    if tau == 1.0:
        sizes[:] = cumsum.shape[1]

    if not allow_zero_sets:
        sizes[sizes == 0] = 1

    S = list()
    for i in range(I.shape[0]):
        S = S + [I[i, 0:sizes[i]],]

    return S


def get_tau(score, target, I, ordered, cumsum, penalty, randomized, allow_zero_sets):
    """Get the 'p-value' for one example."""
    idx = np.where(I == target)
    tau_nonrandom = cumsum[idx]

    if not randomized:
        return tau_nonrandom + penalty[0]
    
    U = np.random.random()

    if idx == (0, 0):
        if not allow_zero_sets:
            return tau_nonrandom + penalty[0]
        else:
            return U * tau_nonrandom + penalty[0] 
    else:
        return U * ordered[idx] + cumsum[(idx[0], idx[1]-1)] + (penalty[0:(idx[1][0]+1)]).sum()


def giq(scores, targets, I, ordered, cumsum, penalties, randomized, allow_zero_sets):
    """Generalized inverse quantile conformity score function."""
    E = -np.ones((scores.shape[0],))
    for i in range(scores.shape[0]):
        E[i] = get_tau(
            scores[i:i+1, :], targets[i].item(), I[i:i+1, :],
            ordered[i:i+1, :], cumsum[i:i+1, :], penalties[0, :],
            randomized=randomized, allow_zero_sets=allow_zero_sets
        )
    return E


# ============================================================
# AUTOMATIC PARAMETER TUNING FUNCTIONS
# ============================================================

class ConformalModelLogits(nn.Module):
    """Conformal model that works directly on logits (for parameter tuning)."""
    def __init__(self, model, calib_loader, alpha, kreg=None, lamda=None, 
                 randomized=True, allow_zero_sets=False, naive=False):
        super(ConformalModelLogits, self).__init__()
        self.model = model 
        self.alpha = alpha
        self.randomized = randomized
        self.allow_zero_sets = allow_zero_sets
        self.T = platt_logits(self, calib_loader)

        self.penalties = np.zeros((1, calib_loader.dataset[0][0].shape[0]))
        if kreg is not None and not naive:
            self.penalties[:, kreg:] += lamda
            
        self.Qhat = 1 - alpha
        if not naive:
            self.Qhat = conformal_calibration_logits(self, calib_loader)

    def forward(self, logits, randomized=None, allow_zero_sets=None):
        if randomized is None:
            randomized = self.randomized
        if allow_zero_sets is None:
            allow_zero_sets = self.allow_zero_sets
        
        with torch.no_grad():
            logits_numpy = logits.detach().cpu().numpy()
            scores = softmax(logits_numpy / self.T.item(), axis=1)

            I, ordered, cumsum = sort_sum(scores)

            S = gcq(scores, self.Qhat, I=I, ordered=ordered, cumsum=cumsum, 
                   penalties=self.penalties, randomized=randomized, 
                   allow_zero_sets=allow_zero_sets)

        return logits, S


def pick_kreg(paramtune_logits, alpha):
    """Pick optimal kreg."""
    gt_locs_kstar = np.array([
        np.where(np.argsort(x[0]).flip(dims=(0,)) == x[1])[0][0] 
        for x in paramtune_logits
    ])
    kstar = np.quantile(gt_locs_kstar, 1 - alpha, interpolation='higher') + 1
    return int(kstar)


def pick_lamda_size(model, paramtune_loader, alpha, kreg, randomized, allow_zero_sets):
    """Pick optimal lamda to minimize prediction set size."""
    best_size = iter(paramtune_loader).__next__()[0][1].shape[0]  # number of classes 
    lamda_star = 0.001  # default
    
    for temp_lam in [0.001, 0.01, 0.1, 0.2, 0.5]:
        conformal_model = ConformalModelLogits(
            model, paramtune_loader, alpha=alpha, kreg=kreg, 
            lamda=temp_lam, randomized=randomized, 
            allow_zero_sets=allow_zero_sets, naive=False
        )
        top1_avg, topk_avg, cvg_avg, sz_avg = validate(
            paramtune_loader, conformal_model, print_bool=False
        )
        if sz_avg < best_size:
            best_size = sz_avg
            lamda_star = temp_lam
    return lamda_star


def pick_parameters(model, calib_logits, alpha, kreg, lamda, randomized, 
                   allow_zero_sets, pct_paramtune, batch_size, lamda_criterion):
    """Automatically pick kreg and lamda."""
    num_paramtune = int(np.ceil(pct_paramtune * len(calib_logits)))
    paramtune_logits, calib_logits = tdata.random_split(
        calib_logits, [num_paramtune, len(calib_logits) - num_paramtune]
    )
    calib_loader = tdata.DataLoader(calib_logits, batch_size=batch_size, shuffle=False, pin_memory=True)
    paramtune_loader = tdata.DataLoader(paramtune_logits, batch_size=batch_size, shuffle=False, pin_memory=True)

    if kreg is None:
        kreg = pick_kreg(paramtune_logits, alpha)
    if lamda is None:
        lamda = pick_lamda_size(model, paramtune_loader, alpha, kreg, randomized, allow_zero_sets)
    
    print(f"Auto-tuned parameters: kreg={kreg}, lamda={lamda}")
    return kreg, lamda, calib_logits
