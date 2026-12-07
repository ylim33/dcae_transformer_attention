"""Self-contained Paired DCAE / DCAE-CL model, fingerprinted bundle I/O, and trainer (Yan & Zhang, 2016).

Faithfully ports the exact `modern` training definition of `ylim33/dcae_autoencoder_implementation`
(`run_uci.py`, `run_corn.py`, `dcae/models.py`, `dcae/training.py`):
- UCI (`DCAE-CL`): 128 -> 30 -> 20 tanh SAE pretrained on Batch 1 (`steps=400, lr=0.01, corruption=0.1`),
  CG fine-tuned (`steps=1000, l2=0.001`), adapted per target batch `b = batch - 1` using cumulative
  calibration pairs `1..b` with batch-indexed domain `[1.0, j]` (`sup_w=1/16, tr_w=1/8, steps=1000`)
  and `OneVsRestClassifier(LogisticRegression(solver='liblinear', C=1.0, max_iter=2000))`.
- Corn (`DCAE`): 700 -> 15 linear SAE pretrained on unlabeled spectra across all 3 instruments
  (`steps=400, lr=0.001, corruption=0.1, l2=0.001`), CG fine-tuned on standardized master targets
  (`steps=1000, l2=0.0001`), jointly adapted across `(m5, mp5, mp6)` (`sup_w=2.0, tr_w=16.0, steps=1000`),
  followed by `Ridge(alpha=1.0)` on physical master targets.
- Strict Cache Fingerprinting & Convergence Diagnostics: Every `.pt` bundle stores a SHA-256
  `cache_fingerprint` binding trainer code, dataset content, and all training/query parameters, plus
  full `optimization_status` (`loss`, `iterations`, `evaluations`, `converged`, `message`). Any missing
  or mismatched fingerprint triggers a clean retrain instead of returning stale weights.
"""
from __future__ import annotations
import copy
import hashlib
import json
import os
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
FORMAT_VERSION = 2
_THIS_FILE = Path(__file__).resolve()
_UCI_SAE_CACHE: dict[tuple[str, int], tuple["StackedAutoencoder", dict, dict]] = {}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def _sha256_arrays(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        a = np.ascontiguousarray(arr)
        h.update(str(a.shape).encode('utf-8'))
        h.update(str(a.dtype).encode('utf-8'))
        h.update(a.tobytes())
    return h.hexdigest()


def compute_bundle_fingerprint(spec_payload: dict) -> str:
    payload = dict(spec_payload, trainer_code_sha256=_sha256_file(_THIS_FILE))
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return _sha256_bytes(canonical)


def _cache_enabled(use_cache: bool) -> bool:
    if not use_cache:
        return False
    return os.environ.get('CD_ATTDCAE_NO_CACHE', '0') not in ('1', 'true', 'TRUE', 'yes')


class StackedAutoencoder(nn.Module):
    def __init__(self, input_dim=128, hidden=(30, 20), outputs=6, activation='tanh', task='classification'):
        super().__init__()
        if activation not in ('tanh', 'linear'):
            raise ValueError('activation must be tanh or linear')
        if task not in ('classification', 'regression'):
            raise ValueError('task must be classification or regression')
        if not hidden or min(input_dim, outputs, *hidden) < 1:
            raise ValueError('Layer dimensions must be positive')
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


def save_bundle(
    path: Path,
    model: DCAE,
    scaler: StandardScaler,
    estimator,
    domain: list[float],
    metadata: dict,
    cache_fingerprint: str,
    optimization_status: dict,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    if model.sae.spec['task'] == 'classification':
        weight = np.vstack([e.coef_[0] for e in estimator.estimators_])
        bias = np.array([e.intercept_[0] for e in estimator.estimators_])
    else:
        weight, bias = estimator.coef_, estimator.intercept_
    torch.save(
        dict(
            format_version=FORMAT_VERSION,
            cache_fingerprint=cache_fingerprint,
            spec=model.spec,
            state_dict=model.state_dict(),
            feature_mean=torch.as_tensor(scaler.mean_),
            feature_scale=torch.as_tensor(scaler.scale_),
            divider=2.0,
            predictor_weight=torch.as_tensor(weight),
            predictor_bias=torch.as_tensor(bias),
            domain=list(domain),
            metadata=metadata,
            optimization_status=optimization_status,
        ),
        path,
    )


def load_bundle(path: Path, expected_fingerprint: str | None = None):
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    if bundle.get('format_version') not in (1, FORMAT_VERSION):
        raise ValueError(f"Unsupported DCAE bundle version: {bundle.get('format_version')}")
    if expected_fingerprint is not None and bundle.get('cache_fingerprint') != expected_fingerprint:
        raise ValueError("Cached DCAE bundle fingerprint mismatch.")
    spec = bundle['spec']
    with torch.random.fork_rng(devices=[]):
        model = DCAE(StackedAutoencoder(**spec['sae']), spec['domain_dim'], spec['correction_hidden'])
    model.load_state_dict(bundle['state_dict'])
    model.eval()
    return model, bundle


def minimize_cg(parameters, objective, max_iter: int = 1000) -> dict:
    """Deterministic SciPy Conjugate-Gradient optimizer recording full convergence status."""
    if max_iter < 1:
        raise ValueError('max_iter must be positive')
    params = [p for p in parameters if p.requires_grad]
    if any(p.device.type != 'cpu' or p.dtype != DTYPE for p in params):
        raise ValueError('SciPy CG requires CPU float64 parameters')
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
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite loss during CG')
        loss.backward()
        grad = np.concatenate(
            [p.grad.detach().numpy().ravel() if p.grad is not None else np.zeros(p.numel()) for p in params]
        )
        if not np.isfinite(grad).all():
            raise FloatingPointError('Nonfinite gradient during CG')
        return float(loss.detach()), grad

    init = np.concatenate([p.detach().numpy().ravel() for p in params])
    res = minimize(evaluate, init, jac=True, method='CG', options={'maxiter': max_iter, 'gtol': 1e-5})
    restore(res.x)
    return dict(
        loss=float(res.fun),
        iterations=int(res.nit),
        evaluations=int(res.nfev),
        converged=bool(res.success),
        message=str(res.message),
    )


def _supervised_loss(logits, target, task: str):
    return F.cross_entropy(logits, target) / logits.shape[1] if task == 'classification' else F.mse_loss(logits, target)


def pretrain_sae(sae: StackedAutoencoder, x: torch.Tensor, steps=400, lr=0.01, corruption=0.1, l2=0.0) -> dict:
    if steps < 1 or not 0.0 <= corruption < 1.0:
        raise ValueError('Invalid pretraining steps or corruption rate')
    x = x.detach()
    history = []
    for i, enc in enumerate(sae.enc):
        dec = sae.dec[len(sae.enc) - 1 - i]
        opt = torch.optim.Adam([enc.weight, enc.bias, dec.bias], lr=lr)
        for _ in range(steps):
            noisy = x * (torch.rand_like(x) > corruption)
            h = sae.activate(enc(noisy))
            rec = sae.activate(F.linear(h, enc.weight.T, dec.bias))
            loss = F.mse_loss(rec, x) + l2 * 2.0 * enc.weight.square().sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            dec.weight.copy_(enc.weight.T)
            x = sae.activate(enc(x)).detach()
        history.append(float(loss.detach()))
    return dict(
        optimizer='Adam',
        steps_per_layer=int(steps),
        final_layer_losses=history,
        corruption=float(corruption),
        lr=float(lr),
        l2=float(l2),
    )


def fine_tune_sae(sae: StackedAutoencoder, x: torch.Tensor, y: torch.Tensor, steps=1000, l2=0.001) -> dict:
    def obj():
        reg = sum(layer.weight.square().sum() for layer in [*sae.enc, sae.head])
        return _supervised_loss(sae(x), y, sae.spec['task']) + l2 * reg

    status = minimize_cg([*sae.enc.parameters(), *sae.head.parameters()], obj, steps)
    sae.initialize_decoder_from_encoder()
    return status


def fit_dcae(
    model: DCAE,
    x: torch.Tensor,
    y: torch.Tensor,
    domain: torch.Tensor,
    rec_x: torch.Tensor,
    rec_d: torch.Tensor,
    ps: torch.Tensor,
    pt: torch.Tensor,
    psd: torch.Tensor,
    ptd: torch.Tensor,
    steps: int = 1000,
    sup_w: float = 1 / 16,
    tr_w: float = 1 / 8,
) -> dict:
    if len(ps) != len(pt) or len(ps) == 0:
        raise ValueError('Nonempty, matched source/target calibration pairs required')

    def obj():
        rec = F.mse_loss(model.reconstruct(rec_x, rec_d), rec_x)
        sup = _supervised_loss(model(x, domain), y, model.sae.spec['task'])
        tr = F.mse_loss(model.encode(ps, psd), model.encode(pt, ptd))
        return rec + sup_w * sup + tr_w * tr

    return minimize_cg(model.parameters(), obj, steps)


def _uci_fingerprint(data_path: Path, budget: int, seed: int, batch: int, variant: str, steps: int, pretrain_steps: int) -> str:
    return compute_bundle_fingerprint(
        dict(
            dataset='UCI',
            data_sha256=_sha256_file(data_path),
            variant=variant,
            fidelity='modern',
            budget=int(budget),
            seed=int(seed),
            batch=int(batch),
            hidden=[30, 20],
            pretrain_steps=int(pretrain_steps),
            steps=int(steps),
            sup_w=1 / 16,
            tr_w=1 / 8,
            cg_num_threads=2,
        )
    )


def get_or_train_uci_bundle(
    ckpt_path: Path,
    data_path: Path,
    budget: int,
    seed: int,
    batch: int,
    variant: str = 'cl',
    steps: int = 1000,
    pretrain_steps: int = 400,
    use_cache: bool = True,
):
    """Load fingerprint-verified UCI paired DCAE-CL bundle or train from scratch."""
    if batch not in range(2, 11):
        raise ValueError(f"UCI target batch must be in 2..10, got {batch}")
    data_path = Path(data_path)
    ckpt_path = Path(ckpt_path)
    fp = _uci_fingerprint(data_path, budget, seed, batch, variant, steps, pretrain_steps)

    if _cache_enabled(use_cache) and ckpt_path.exists():
        try:
            return load_bundle(ckpt_path, expected_fingerprint=fp)
        except (ValueError, KeyError, RuntimeError):
            pass

    x, labels, ps, pt, _, scaler = load_uci(data_path, budget=budget)
    y0 = torch.tensor(labels[0], dtype=torch.long)
    source_domain = domain_rows([1.0, 0.0], len(x[0]))

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        sae_key = (_sha256_file(data_path), int(seed), int(pretrain_steps), int(steps))
        if sae_key in _UCI_SAE_CACHE:
            sae_cached, pre_status, sup_status = _UCI_SAE_CACHE[sae_key]
            sae = copy.deepcopy(sae_cached)
        else:
            torch.manual_seed(seed)
            np.random.seed(seed)
            sae = StackedAutoencoder(input_dim=128, hidden=(30, 20), outputs=6, activation='tanh', task='classification')
            pre_status = pretrain_sae(sae, x[0], steps=pretrain_steps, lr=0.01, corruption=0.1, l2=0.0)
            sup_status = fine_tune_sae(sae, x[0], y0, steps=steps, l2=0.001)
            _UCI_SAE_CACHE[sae_key] = (copy.deepcopy(sae), pre_status, sup_status)

        b = batch - 1
        torch.manual_seed(seed * 100 + batch)
        model = DCAE(sae, domain_dim=2, correction_hidden=(6 if variant == 'cl' else None))
        pair_source = torch.cat(ps[:b])
        pair_target = torch.cat(pt[:b])
        dps = domain_rows([1.0, 0.0], len(pair_source))
        dpt = torch.cat([domain_rows([1.0, float(j + 1)], len(pt[j])) for j in range(b)])
        dcae_status = fit_dcae(
            model,
            x[0],
            y0,
            source_domain,
            x[0],
            source_domain,
            pair_source,
            pair_target,
            dps,
            ptd=dpt,
            steps=steps,
            sup_w=1 / 16,
            tr_w=1 / 8,
        )
        model.eval()
        with torch.inference_mode():
            source_z = model.encode(x[0], source_domain).numpy()
    finally:
        torch.set_num_threads(prev_threads)
    estimator = OneVsRestClassifier(LogisticRegression(solver='liblinear', C=1.0, max_iter=2000)).fit(source_z, labels[0])

    opt_status = dict(pretrain=pre_status, supervised=sup_status, dcae=dcae_status)
    meta = dict(dataset='UCI', seed=int(seed), batch=int(batch), budget=int(budget), variant=variant, fidelity='modern')
    save_bundle(ckpt_path, model, scaler, estimator, domain=[1.0, float(b)], metadata=meta, cache_fingerprint=fp, optimization_status=opt_status)
    (ckpt_path.parent / f'fit_seed{seed}_batch{batch}.json').write_text(json.dumps(opt_status, indent=2), encoding='utf-8')
    return load_bundle(ckpt_path, expected_fingerprint=fp)


def _corn_fingerprint(
    data_sha: str,
    budget: int,
    seed: int,
    fold: int,
    dev: int,
    x_scaling: str,
    steps: int,
    pretrain_steps: int,
) -> str:
    return compute_bundle_fingerprint(
        dict(
            dataset='corn',
            data_sha256=data_sha,
            fidelity='modern',
            x_scaling=x_scaling,
            budget=int(budget),
            seed=int(seed),
            fold=int(fold),
            target_device=int(dev),
            hidden=[15],
            pretrain_steps=int(pretrain_steps),
            steps=int(steps),
            sup_w=2.0,
            tr_w=16.0,
            cg_num_threads=2,
        )
    )


def get_or_train_corn_bundle(
    ckpt_path: Path,
    raw: list[np.ndarray],
    targets: np.ndarray,
    tr_idx: np.ndarray,
    budget: int,
    seed: int,
    fold: int,
    dev: int,
    x_scaling: str = 'source-train',
    steps: int = 1000,
    pretrain_steps: int = 400,
    use_cache: bool = True,
):
    """Load fingerprint-verified Corn paired DCAE bundle or train from scratch."""
    if dev not in (1, 2):
        raise ValueError(f"Corn target device must be 1 or 2, got {dev}")
    ckpt_path = Path(ckpt_path)
    data_sha = _sha256_arrays(*raw, targets, tr_idx)
    fp = _corn_fingerprint(data_sha, budget, seed, fold, dev, x_scaling, steps, pretrain_steps)

    if _cache_enabled(use_cache) and ckpt_path.exists():
        try:
            return load_bundle(ckpt_path, expected_fingerprint=fp)
        except (ValueError, KeyError, RuntimeError):
            pass

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        torch.manual_seed(seed * 100 + fold)
        np.random.seed(seed * 100 + fold)
        train, test, calibration = corn_split(tr_idx, fold, budget=budget)
        scaler = StandardScaler().fit(np.vstack(raw) if x_scaling == 'all-unlabelled' else raw[0][train])
        y_scaler = StandardScaler().fit(targets[train])
        x = [as_tensor(scaler.transform(v) / 2.0) for v in raw]
        y = as_tensor(y_scaler.transform(targets[train]))
        all_x = torch.cat(x)

        n_samples = len(raw[0])
        domains = [domain_rows(np.eye(3)[i], n_samples) for i in range(3)]
        all_domains = torch.cat(domains)

        sae = StackedAutoencoder(input_dim=raw[0].shape[1], hidden=(15,), outputs=targets.shape[1], activation='linear', task='regression')
        pre_status = pretrain_sae(sae, all_x, steps=pretrain_steps, lr=0.001, corruption=0.1, l2=0.001)
        sup_status = fine_tune_sae(sae, x[0][train], y, steps=steps, l2=0.0001)

        model = DCAE(sae, domain_dim=3, correction_hidden=None)
        ps = x[0][calibration].repeat(2, 1)
        pt = torch.cat([v[calibration] for v in x[1:]])
        dps = domains[0][calibration].repeat(2, 1)
        dpt = torch.cat([v[calibration] for v in domains[1:]])
        dcae_status = fit_dcae(
            model,
            x[0][train],
            y,
            domains[0][train],
            all_x,
            all_domains,
            ps,
            pt,
            dps,
            dpt,
            steps=steps,
            sup_w=2.0,
            tr_w=16.0,
        )
        model.eval()
        with torch.inference_mode():
            z = model.encode(x[0][train], domains[0][train]).numpy()
    finally:
        torch.set_num_threads(prev_threads)
    estimator = Ridge(alpha=1.0).fit(z, targets[train])

    opt_status = dict(
        pretrain=pre_status,
        supervised=sup_status,
        dcae=dcae_status,
        calibration_indices=calibration.tolist(),
        test_indices=np.flatnonzero(test).tolist(),
        y_scaler_mean=y_scaler.mean_.tolist(),
        y_scaler_scale=y_scaler.scale_.tolist(),
    )

    # If standard naming convention is used, save both sibling slave devices from this single joint fold fit
    expected_std_name = f'seed{seed}_fold{fold}_device{dev}.pt'
    if ckpt_path.name == expected_std_name:
        for d_save in (1, 2):
            p_save = ckpt_path.parent / f'seed{seed}_fold{fold}_device{d_save}.pt'
            fp_save = _corn_fingerprint(data_sha, budget, seed, fold, d_save, x_scaling, steps, pretrain_steps)
            meta_d = dict(
                dataset='corn',
                seed=int(seed),
                fold=int(fold),
                target_device=int(d_save),
                budget=int(budget),
                fidelity='modern',
                x_scaling=x_scaling,
            )
            save_bundle(p_save, model, scaler, estimator, domain=np.eye(3)[d_save].tolist(), metadata=meta_d, cache_fingerprint=fp_save, optimization_status=opt_status)
        (ckpt_path.parent / f'fit_seed{seed}_fold{fold}.json').write_text(json.dumps(opt_status, indent=2), encoding='utf-8')
    else:
        meta = dict(
            dataset='corn',
            seed=int(seed),
            fold=int(fold),
            target_device=int(dev),
            budget=int(budget),
            fidelity='modern',
            x_scaling=x_scaling,
        )
        save_bundle(ckpt_path, model, scaler, estimator, domain=np.eye(3)[dev].tolist(), metadata=meta, cache_fingerprint=fp, optimization_status=opt_status)

    return load_bundle(ckpt_path, expected_fingerprint=fp)
