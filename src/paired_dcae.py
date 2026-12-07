"""Self-contained Paired DCAE / DCAE-CL model, bundle I/O, and on-the-fly trainer (Yan & Zhang, 2016).

Allows clean-clone reproducibility of all semi-supervised calibration budget experiments (B > 0)
without external repositories or pre-uploaded binary .pt checkpoints.
"""
from __future__ import annotations
import copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler

from data_utils import as_tensor, domain_rows, load_uci, corn_split

DTYPE = torch.float64


class StackedAutoencoder(nn.Module):
    def __init__(self, input_dim=128, hidden=(30, 20), outputs=6, activation='tanh', task='classification'):
        super().__init__()
        self.spec = dict(input_dim=input_dim, hidden=list(hidden), outputs=outputs, activation=activation, task=task)
        dims = [input_dim, *hidden]
        self.enc = nn.ModuleList(nn.Linear(a, b, dtype=DTYPE) for a, b in zip(dims[:-1], dims[1:]))
        self.dec = nn.ModuleList(nn.Linear(b, a, dtype=DTYPE) for a, b in reversed(list(zip(dims[:-1], dims[1:]))))
        self.head = nn.Linear(hidden[-1], outputs, dtype=DTYPE)
        for layer in [*self.enc, *self.dec, self.head]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def activate(self, value):
        return torch.tanh(value) if self.spec['activation'] == 'tanh' else value

    def encode(self, x):
        for layer in self.enc:
            x = self.activate(layer(x))
        return x

    def forward(self, x):
        return self.head(self.encode(x))

    @torch.no_grad()
    def initialize_decoder_from_encoder(self):
        for encoder, decoder in zip(self.enc, reversed(self.dec)):
            decoder.weight.copy_(encoder.weight.T)


class DCAE(nn.Module):
    def __init__(self, sae, domain_dim=2, correction_hidden=6):
        super().__init__()
        self.sae = copy.deepcopy(sae)
        self.spec = dict(sae=copy.deepcopy(sae.spec), domain_dim=domain_dim, correction_hidden=correction_hidden)
        if correction_hidden is None:
            self.cor = nn.Linear(domain_dim, sae.enc[0].out_features, bias=False, dtype=DTYPE)
            nn.init.xavier_uniform_(self.cor.weight)
        else:
            self.cor0 = nn.Linear(domain_dim, correction_hidden, bias=False, dtype=DTYPE)
            self.cor1 = nn.Linear(correction_hidden, sae.enc[0].out_features, bias=False, dtype=DTYPE)
            nn.init.zeros_(self.cor0.weight)
            nn.init.xavier_uniform_(self.cor1.weight)
        nn.init.xavier_uniform_(self.sae.head.weight)
        nn.init.zeros_(self.sae.head.bias)

    def correction(self, domain):
        if self.spec['correction_hidden'] is None:
            return self.cor(domain)
        return self.cor1(torch.tanh(self.cor0(domain)))

    def encode(self, x, domain):
        for i, layer in enumerate(self.sae.enc):
            x = self.sae.activate(layer(x) + (self.correction(domain) if i == 0 else 0))
        return x

    def reconstruct(self, x, domain):
        x = self.encode(x, domain)
        for i, layer in enumerate(self.sae.dec):
            if i == len(self.sae.dec) - 1:
                x = x - self.correction(domain)
            x = self.sae.activate(layer(x))
        return x

    def forward(self, x, domain):
        return self.sae.head(self.encode(x, domain))


def save_bundle(path: Path, model, scaler, estimator, domain, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    if model.sae.spec['task'] == 'classification':
        weight = np.vstack([e.coef_[0] for e in estimator.estimators_])
        bias = np.array([e.intercept_[0] for e in estimator.estimators_])
    else:
        weight, bias = estimator.coef_, estimator.intercept_
    torch.save(dict(
        format_version=1, spec=model.spec, state_dict=model.state_dict(),
        feature_mean=torch.as_tensor(scaler.mean_),
        feature_scale=torch.as_tensor(scaler.scale_), divider=2.0,
        predictor_weight=torch.as_tensor(weight),
        predictor_bias=torch.as_tensor(bias), domain=list(domain),
        metadata=metadata,
    ), path)


def load_bundle(path: Path):
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    if bundle.get('format_version') != 1:
        raise ValueError('Unsupported DCAE bundle version')
    spec = bundle['spec']
    with torch.random.fork_rng(devices=[]):
        model = DCAE(StackedAutoencoder(**spec['sae']), spec['domain_dim'], spec['correction_hidden'])
    model.load_state_dict(bundle['state_dict'])
    model.eval()
    return model, bundle


def _minimize_cg(parameters, objective, max_iter=1000):
    params = [p for p in parameters if p.requires_grad]
    sizes = [p.numel() for p in params]

    def restore(flat):
        offset = 0
        with torch.no_grad():
            for p, sz in zip(params, sizes):
                p.copy_(torch.from_numpy(flat[offset:offset + sz]).reshape(p.shape))
                offset += sz

    def evaluate(flat):
        restore(flat)
        for p in params:
            p.grad = None
        loss = objective()
        loss.backward()
        grad = np.concatenate([p.grad.detach().numpy().ravel() if p.grad is not None else np.zeros(p.numel()) for p in params])
        return float(loss.detach()), grad

    init = np.concatenate([p.detach().numpy().ravel() for p in params])
    res = minimize(evaluate, init, jac=True, method='CG', options={'maxiter': max_iter, 'gtol': 1e-5})
    restore(res.x)
    return float(res.fun)


def _supervised_loss(logits, target, task):
    return F.cross_entropy(logits, target) / logits.shape[1] if task == 'classification' else F.mse_loss(logits, target)


def _pretrain_sae(sae, x, steps=400, lr=0.01, corruption=0.1):
    x = x.detach()
    for i, enc in enumerate(sae.enc):
        dec = sae.dec[len(sae.enc) - 1 - i]
        opt = torch.optim.Adam([enc.weight, enc.bias, dec.bias], lr=lr)
        for _ in range(steps):
            noisy = x * (torch.rand_like(x) > corruption)
            h = sae.activate(enc(noisy))
            rec = sae.activate(F.linear(h, enc.weight.T, dec.bias))
            loss = F.mse_loss(rec, x)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            dec.weight.copy_(enc.weight.T)
            x = sae.activate(enc(x)).detach()


def _fine_tune_sae(sae, x, y, steps=1000, l2=0.001):
    def obj():
        reg = sum(layer.weight.square().sum() for layer in [*sae.enc, sae.head])
        return _supervised_loss(sae(x), y, sae.spec['task']) + l2 * reg
    _minimize_cg([*sae.enc.parameters(), *sae.head.parameters()], obj, steps)
    sae.initialize_decoder_from_encoder()


def _fit_dcae(model, x, y, domain, rec_x, rec_d, ps, pt, psd, ptd, steps=1000, sup_w=1/16, tr_w=1/8):
    def obj():
        rec = F.mse_loss(model.reconstruct(rec_x, rec_d), rec_x)
        sup = _supervised_loss(model(x, domain), y, model.sae.spec['task'])
        tr = F.mse_loss(model.encode(ps, psd), model.encode(pt, ptd))
        return rec + sup_w * sup + tr_w * tr
    _minimize_cg(model.parameters(), obj, steps)


def get_or_train_uci_bundle(ckpt_path: Path, data_path: Path, budget: int, seed: int, batch: int):
    """Load cached UCI paired DCAE-CL bundle or train from scratch on the fly."""
    if ckpt_path.exists():
        return load_bundle(ckpt_path)
    torch.manual_seed(seed)
    np.random.seed(seed)
    x, labels, src_pairs, tar_pairs, _, scaler = load_uci(data_path, budget=budget)
    sae = StackedAutoencoder(input_dim=128, hidden=(30, 20), outputs=6, activation='tanh', task='classification')
    _pretrain_sae(sae, x[0], steps=400, lr=0.01, corruption=0.1)
    y0 = torch.as_tensor(labels[0], dtype=torch.long)
    _fine_tune_sae(sae, x[0], y0, steps=1000, l2=0.001)
    model = DCAE(sae, domain_dim=2, correction_hidden=6)
    bi = batch - 1
    d0 = domain_rows([1.0, 0.0], len(x[0]))
    db = domain_rows([0.0, 1.0], len(x[bi]))
    rec_x = torch.cat([x[0], x[bi]], dim=0)
    rec_d = torch.cat([d0, db], dim=0)
    ps, pt = src_pairs[bi - 1], tar_pairs[bi - 1]
    _fit_dcae(
        model, x[0], y0, d0, rec_x, rec_d,
        ps, pt, domain_rows([1.0, 0.0], len(ps)), domain_rows([0.0, 1.0], len(pt)),
        steps=1000, sup_w=1 / 16, tr_w=1 / 8,
    )
    model.eval()
    with torch.inference_mode():
        z0 = model.encode(x[0], d0).numpy()
    clf = OneVsRestClassifier(LogisticRegression(C=1.0)).fit(z0, labels[0])
    save_bundle(ckpt_path, model, scaler, clf, domain=[0.0, 1.0], metadata=dict(seed=seed, batch=batch, budget=budget))
    return load_bundle(ckpt_path)


def get_or_train_corn_bundle(ckpt_path: Path, raw: list[np.ndarray], targets: np.ndarray, tr_idx: np.ndarray, budget: int, seed: int, fold: int, dev: int):
    """Load cached Corn paired DCAE bundle or train from scratch on the fly."""
    if ckpt_path.exists():
        return load_bundle(ckpt_path)
    torch.manual_seed(seed * 100 + fold * 10 + dev)
    np.random.seed(seed * 100 + fold * 10 + dev)
    train, _, cal = corn_split(tr_idx, fold, budget=budget)
    scaler = StandardScaler().fit(raw[0][train])
    xm = as_tensor(scaler.transform(raw[0][train]) / 2.0)
    ym = as_tensor(targets[train])
    sae = StackedAutoencoder(input_dim=700, hidden=(20,), outputs=4, activation='linear', task='regression')
    _pretrain_sae(sae, xm, steps=300, lr=0.005, corruption=0.0)
    _fine_tune_sae(sae, xm, ym, steps=600, l2=0.001)
    model = DCAE(sae, domain_dim=3, correction_hidden=None)
    dm = domain_rows([1.0, 0.0, 0.0], len(xm))
    dom_vec = [0.0, 1.0, 0.0] if dev == 1 else [0.0, 0.0, 1.0]
    ps = as_tensor(scaler.transform(raw[0][cal]) / 2.0)
    pt = as_tensor(scaler.transform(raw[dev][cal]) / 2.0)
    _fit_dcae(
        model, xm, ym, dm, xm, dm,
        ps, pt, domain_rows([1.0, 0.0, 0.0], len(ps)), domain_rows(dom_vec, len(pt)),
        steps=600, sup_w=1 / 16, tr_w=1 / 8,
    )
    model.eval()
    with torch.inference_mode():
        zm = model.encode(xm, dm).numpy()
    reg = Ridge(alpha=1.0).fit(zm, targets[train])
    save_bundle(ckpt_path, model, scaler, reg, domain=dom_vec, metadata=dict(seed=seed, fold=fold, dev=dev, budget=budget))
    return load_bundle(ckpt_path)
