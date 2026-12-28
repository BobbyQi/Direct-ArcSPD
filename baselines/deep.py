"""Study-specific PyTorch heads. External architectures are imported at runtime."""

import copy
import random
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset

from direct_arcspd.prediction import splits
from direct_arcspd.sampling import indices as frames

N_ROIS = 200


def standardize_view(x, axis):
    """Standardize selected frames before padding, without altering the input."""
    mean = x.mean(axis=axis, keepdims=True, dtype=np.float64)
    sd = x.std(axis=axis, keepdims=True, dtype=np.float64)
    sd[sd < 1e-6] = 1
    return ((x - mean) / sd).astype(np.float32)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class IndexDataset(Dataset):
    def __init__(self, indices):
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        return int(self.indices[item])


class BNTRegressor(nn.Module):
    """Official BNT encoder with a matched multitask/covariate head."""

    def __init__(self, covariate_dim: int, dropout: float):
        from omegaconf import OmegaConf
        from source.models.BNT.bnt import BrainNetworkTransformer

        config = OmegaConf.create(
            {
                "dataset": {"node_sz": 200},
                "model": {
                    "pos_encoding": "none",
                    "pos_embed_dim": 200,
                    "sizes": [200, 100],
                    "pooling": [False, True],
                    "orthogonal": True,
                    "freeze_center": True,
                    "project_assignment": True,
                },
            }
        )
        super().__init__()
        official = BrainNetworkTransformer(config)
        self.attention_list = official.attention_list
        self.dim_reduction = official.dim_reduction
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(8 * 100 + covariate_dim, 128),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(128, 3),
        )

    def forward(self, matrix, covariates):
        value = matrix
        for encoder in self.attention_list:
            value, _ = encoder(value)
        value = self.dim_reduction(value).flatten(1)
        return self.head(torch.cat([self.dropout(value), covariates], dim=1))


class BolTRegressor(nn.Module):
    """Official BolT encoder with run-averaged multitask regression head."""

    def __init__(self, covariate_dim: int, dropout: float):
        from Models.BolT.bolT import BolT
        from Models.BolT.hyperparams import getHyper_bolT

        super().__init__()
        hp = getHyper_bolT()
        hp.dim = 200
        hp.nOfLayers = 2
        hp.numHeads = 8
        hp.headDim = 16
        hp.windowSize = 20
        hp.shiftCoeff = 0.4
        hp.fringeCoeff = 2
        hp.drop = dropout
        hp.attnDrop = dropout
        details = SimpleNamespace(nOfClasses=200)
        self.encoder = BolT(hp, details)
        self.encoder.classifierHead = nn.Identity()
        self.head = nn.Sequential(
            nn.Linear(200 + covariate_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 3),
        )

    def forward(self, run_timeseries, covariates):
        embedding, _ = self.encoder(run_timeseries)
        return self.head(torch.cat([embedding, covariates], dim=1))


def build_model(name: str, covariate_dim: int, dropout: float):
    if name == "bnt":
        return BNTRegressor(covariate_dim, dropout)
    if name == "bolt":
        return BolTRegressor(covariate_dim, dropout)
    raise ValueError(name)


def fold_scalers(covariates, targets, fit):
    cov_mean = covariates[fit].mean(0, dtype=np.float64).astype(np.float32)
    cov_scale = covariates[fit].std(0, dtype=np.float64).astype(np.float32)
    cov_scale[cov_scale < 1e-6] = 1
    target_mean = targets[fit].mean(0, dtype=np.float64).astype(np.float32)
    target_scale = targets[fit].std(0, dtype=np.float64).astype(np.float32)
    target_scale[target_scale < 1e-6] = 1
    return cov_mean, cov_scale, target_mean, target_scale


def train_model(
    name,
    matrices,
    timeseries,
    covariates,
    targets,
    fit,
    predict,
    epochs,
    seed,
    args,
    validation=None,
):
    seed_all(seed)
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    cov_mean, cov_scale, target_mean, target_scale = fold_scalers(
        covariates, targets, fit
    )
    cov_tensor = torch.from_numpy((covariates - cov_mean) / cov_scale)
    target_tensor = torch.from_numpy((targets - target_mean) / target_scale)
    model = build_model(name, covariates.shape[1], args.dropout).to(device)
    parameter_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    loader = DataLoader(
        IndexDataset(fit),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
    )
    amp_enabled = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    def forward_indices(indices, training=False):
        indices_np = np.asarray(indices, dtype=int)
        cov = cov_tensor[indices_np].to(device)
        if name == "bolt":
            if training:
                runs = np.random.randint(0, 4, size=len(indices_np))
                starts = np.random.randint(
                    0,
                    1200 - args.bolt_length + 1,
                    size=len(indices_np),
                )
                values = np.stack(
                    [
                        np.asarray(
                            timeseries[i, run, :, start : start + args.bolt_length],
                            np.float32,
                        )
                        for i, run, start in zip(indices_np, runs, starts)
                    ]
                )
                return model(torch.from_numpy(standardize_view(values, -1)).to(device), cov)
            rows = []
            for run in range(4):
                # The public HCP BolT configuration uses 600 points.  Average
                # both non-overlapping halves of every run so all acquired
                # samples contribute without crossing run boundaries.
                for start in (0, 1200 - args.bolt_length):
                    values = np.asarray(
                        timeseries[
                            indices_np, run, :, start : start + args.bolt_length
                        ],
                        np.float32,
                    )
                    rows.append(model(torch.from_numpy(standardize_view(values, -1)).to(device), cov))
            return torch.stack(rows).mean(0)
        values = torch.from_numpy(np.asarray(matrices[indices_np], np.float32)).to(
            device
        )
        return model(values, cov)

    @torch.no_grad()
    def predict_indices(indices):
        model.eval()
        outputs = []
        for batch in DataLoader(IndexDataset(indices), batch_size=args.batch_size):
            estimate = forward_indices(batch.numpy(), training=False)
            outputs.append(estimate.float().cpu().numpy())
        return np.concatenate(outputs) * target_scale + target_mean

    history, best_state, best_epoch, best_mae, stale = [], None, epochs, np.inf, 0
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch in loader:
            batch_np = batch.numpy()
            expected = target_tensor[batch_np].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                estimate = forward_indices(batch_np, training=True)
                loss = nn.functional.mse_loss(estimate, expected)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        record = {"epoch": epoch, "train_loss": float(np.mean(losses))}
        if validation is not None:
            val = predict_indices(validation)
            score = float(np.mean(np.abs(val - targets[validation]) / target_scale))
            record["validation_standardized_mae"] = score
            if score < best_mae - args.min_delta:
                best_mae, best_epoch, stale = score, epoch, 0
                best_state = copy.deepcopy(
                    {k: v.detach().cpu() for k, v in model.state_dict().items()}
                )
            else:
                stale += 1
            if stale >= args.patience:
                history.append(record)
                break
        history.append(record)
    if best_state is not None:
        model.load_state_dict(best_state)
    estimates = predict_indices(predict)
    torch.cuda.empty_cache()
    return estimates, history, int(best_epoch), int(parameter_count)


def _varconet_views(timeseries, indices, max_length, rng):
    """Two independently sampled, zero-padded views for official VarCoNet."""
    batches = [[], []]
    for index in np.asarray(indices, dtype=int):
        for branch in range(2):
            run = int(rng.integers(0, 4))
            length = int(rng.integers(80, max_length + 1))
            start = int(rng.integers(0, 1200 - length + 1))
            view = np.zeros((max_length, N_ROIS), np.float32)
            view[:length] = standardize_view(
                timeseries[index, run, :, start : start + length].T, 0
            )
            batches[branch].append(view)
    return tuple(torch.from_numpy(np.stack(values)) for values in batches)


def _varconet_fixed_views(timeseries, indices, max_length):
    """Four deterministic run-centred views for representation extraction."""
    start = (1200 - max_length) // 2
    views = []
    for run in range(4):
        value = np.asarray(
            timeseries[np.asarray(indices, int), run, :, start : start + max_length],
            np.float32,
        ).transpose(0, 2, 1)
        views.append(standardize_view(value, 1))
    return views


def _fingerprint_accuracy(first, second):
    first = first / np.maximum(np.linalg.norm(first, axis=1, keepdims=True), 1e-8)
    second = second / np.maximum(np.linalg.norm(second, axis=1, keepdims=True), 1e-8)
    similarity = first @ second.T
    truth = np.arange(len(first))
    return float(
        0.5
        * (
            np.mean(similarity.argmax(1) == truth)
            + np.mean(similarity.argmax(0) == truth)
        )
    )


def _train_varconet(timeseries, fit, epochs, seed, args, validation=None):
    from model_scripts.VarCoNet import VarCoNet

    seed_all(seed)
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    config = {
        "layers": 1,
        "n_heads": 2,
        "dim_feedforward": 512,
        "max_length": args.varconet_length,
    }
    model = VarCoNet(config, N_ROIS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.3696167149059363e-4)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        IndexDataset(fit),
        batch_size=args.varconet_batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        drop_last=True,
    )
    rng = np.random.default_rng(seed)

    @torch.no_grad()
    def extract(indices, separate=False):
        model.eval()
        per_run = []
        for values in _varconet_fixed_views(timeseries, indices, args.varconet_length):
            outputs = []
            for start in range(0, len(values), args.varconet_batch_size):
                batch = torch.from_numpy(
                    values[start : start + args.varconet_batch_size]
                ).to(device)
                outputs.append(model(batch).float().cpu().numpy())
            per_run.append(np.concatenate(outputs))
        if separate:
            return np.stack(per_run, axis=1)
        representation = np.mean(per_run, axis=0)
        return representation.astype(np.float32)

    best_state, best_epoch, best_score, stale, history = None, epochs, -np.inf, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch in loader:
            first, second = _varconet_views(
                timeseries, batch.numpy(), args.varconet_length, rng
            )
            first, second = first.to(device), second.to(device)
            optimizer.zero_grad(set_to_none=True)
            z1, z2 = model(first), model(second)
            z1 = nn.functional.normalize(z1, dim=1)
            z2 = nn.functional.normalize(z2, dim=1)
            logits = z1 @ z2.T / 0.05410089573253199
            labels = torch.arange(len(batch), device=device)
            loss = 0.5 * (
                nn.functional.cross_entropy(logits, labels)
                + nn.functional.cross_entropy(logits.T, labels)
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        record = {"epoch": epoch, "train_contrastive_loss": float(np.mean(losses))}
        if validation is not None:
            views = extract(validation, separate=True)
            score = _fingerprint_accuracy(views[:, :2].mean(1), views[:, 2:].mean(1))
            record["validation_fingerprint_accuracy"] = score
            if score > best_score + args.min_delta:
                best_score, best_epoch, stale = score, epoch, 0
                best_state = copy.deepcopy(
                    {
                        key: value.detach().cpu()
                        for key, value in model.state_dict().items()
                    }
                )
            else:
                stale += 1
            if stale >= args.patience:
                history.append(record)
                break
        history.append(record)
    if best_state is not None:
        model.load_state_dict(best_state)
    return (
        model,
        extract,
        history,
        int(best_epoch),
        int(sum(p.numel() for p in model.parameters())),
    )


def _varconet_krr(train_rep, test_rep, covariates, targets, train, test, groups, seed):
    train_rep = train_rep / np.maximum(
        np.linalg.norm(train_rep, axis=1, keepdims=True), 1e-8
    )
    test_rep = test_rep / np.maximum(
        np.linalg.norm(test_rep, axis=1, keepdims=True), 1e-8
    )
    cov_mean = covariates[train].mean(0)
    cov_scale = covariates[train].std(0)
    cov_scale[cov_scale < 1e-6] = 1
    cov_train = (covariates[train] - cov_mean) / cov_scale
    cov_test = (covariates[test] - cov_mean) / cov_scale
    cov_train /= np.sqrt(cov_train.shape[1])
    cov_test /= np.sqrt(cov_test.shape[1])
    kernel_train = train_rep @ train_rep.T + cov_train @ cov_train.T
    kernel_test = test_rep @ train_rep.T + cov_test @ cov_train.T
    alphas = np.logspace(-3, 3, 13)
    inner = GroupKFold(n_splits=4, shuffle=True, random_state=seed)
    selected, predictions = [], np.zeros((len(test), targets.shape[1]), np.float32)
    for target_index in range(targets.shape[1]):
        losses = np.zeros(len(alphas), np.float64)
        for inner_train, inner_val in inner.split(
            np.zeros(len(train)), groups=groups[train]
        ):
            y_mean = float(targets[train[inner_train], target_index].mean())
            for alpha_index, alpha in enumerate(alphas):
                estimator = KernelRidge(alpha=float(alpha), kernel="precomputed")
                estimator.fit(
                    kernel_train[np.ix_(inner_train, inner_train)],
                    targets[train[inner_train], target_index] - y_mean,
                )
                estimate = (
                    estimator.predict(kernel_train[np.ix_(inner_val, inner_train)])
                    + y_mean
                )
                losses[alpha_index] += np.mean(
                    np.abs(estimate - targets[train[inner_val], target_index])
                )
        alpha = float(alphas[np.argmin(losses)])
        selected.append(alpha)
        y_mean = float(targets[train, target_index].mean())
        estimator = KernelRidge(alpha=alpha, kernel="precomputed")
        estimator.fit(kernel_train, targets[train, target_index] - y_mean)
        predictions[:, target_index] = estimator.predict(kernel_test) + y_mean
    return predictions, selected


def _fit_hcp_brainnetcnn_once(
    matrices: np.ndarray,
    covariates: np.ndarray,
    targets: np.ndarray,
    fit: np.ndarray,
    predict: np.ndarray,
    epochs: int,
    seed: int,
    args,
    validation: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict], int, int]:
    """Fit one leakage-safe multitask BrainNetCNN model."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device_name = (
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    device = torch.device(device_name)
    matrix_mean = matrices[fit].mean(axis=0, dtype=np.float64).astype(np.float32)
    matrix_scale = matrices[fit].std(axis=0, dtype=np.float64).astype(np.float32)
    matrix_scale[matrix_scale < 1e-5] = 1.0
    cov_mean = covariates[fit].mean(axis=0, dtype=np.float64).astype(np.float32)
    cov_scale = covariates[fit].std(axis=0, dtype=np.float64).astype(np.float32)
    cov_scale[cov_scale < 1e-5] = 1.0
    target_mean = targets[fit].mean(axis=0, dtype=np.float64).astype(np.float32)
    target_scale = targets[fit].std(axis=0, dtype=np.float64).astype(np.float32)
    target_scale[target_scale < 1e-5] = 1.0

    class ConnectomeDataset(Dataset):
        def __init__(self, indices: np.ndarray):
            self.indices = np.asarray(indices, dtype=int)

        def __len__(self) -> int:
            return len(self.indices)

        def __getitem__(self, item: int):
            index = int(self.indices[item])
            matrix = (matrices[index] - matrix_mean) / matrix_scale
            cov = (covariates[index] - cov_mean) / cov_scale
            target = (targets[index] - target_mean) / target_scale
            return (
                matrix.astype(np.float32),
                cov.astype(np.float32),
                target.astype(np.float32),
            )

    class EdgeToEdge(nn.Module):
        def __init__(self):
            super().__init__()
            self.row = nn.Conv2d(1, args.e2e_filters, (1, N_ROIS))
            self.column = nn.Conv2d(1, args.e2e_filters, (N_ROIS, 1))

        def forward(self, matrix):
            row = self.row(matrix).expand(-1, -1, -1, N_ROIS)
            column = self.column(matrix).expand(-1, -1, N_ROIS, -1)
            return row + column

    class BrainNetCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.e2e = EdgeToEdge()
            self.e2n = nn.Conv2d(args.e2e_filters, args.e2n_filters, (1, N_ROIS))
            self.n2g = nn.Conv2d(args.e2n_filters, args.graph_dim, (N_ROIS, 1))
            self.activation = nn.LeakyReLU(0.1)
            self.dropout = nn.Dropout(args.dropout)
            self.head = nn.Sequential(
                nn.Linear(args.graph_dim + covariates.shape[1], args.hidden_dim),
                nn.LeakyReLU(0.1),
                nn.Dropout(args.dropout),
                nn.Linear(args.hidden_dim, targets.shape[1]),
            )

        def forward(self, matrix, cov):
            value = matrix.unsqueeze(1)
            value = self.dropout(self.activation(self.e2e(value)))
            value = self.dropout(self.activation(self.e2n(value)))
            embedding = self.dropout(self.activation(self.n2g(value))).flatten(1)
            return self.head(torch.cat([embedding, cov], dim=1))

    model = BrainNetCNN().to(device)
    parameter_count = sum(value.numel() for value in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        ConnectomeDataset(fit),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device_name == "cuda",
        generator=generator,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device_name == "cuda")

    def predict_indices(indices: np.ndarray) -> np.ndarray:
        model.eval()
        rows = []
        evaluation = DataLoader(
            ConnectomeDataset(indices),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=device_name == "cuda",
        )
        with torch.no_grad():
            for matrix, cov, _ in evaluation:
                matrix = matrix.to(device, non_blocking=True)
                cov = cov.to(device, non_blocking=True)
                with torch.autocast(
                    "cuda",
                    dtype=torch.float16,
                    enabled=args.amp and device_name == "cuda",
                ):
                    prediction = model(matrix, cov)
                rows.append(prediction.float().cpu().numpy())
        return np.concatenate(rows) * target_scale + target_mean

    history, best_state = [], None
    best_epoch, best_mae, stale = max(epochs, 1), np.inf, 0
    for epoch in range(1, max(epochs, 1) + 1):
        model.train()
        losses = []
        for matrix, cov, target in loader:
            matrix = matrix.to(device, non_blocking=True)
            cov = cov.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda",
                dtype=torch.float16,
                enabled=args.amp and device_name == "cuda",
            ):
                estimate = model(matrix, cov)
                loss = nn.functional.mse_loss(estimate, target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()
        record = {"epoch": epoch, "train_loss": float(np.mean(losses))}
        if validation is not None:
            estimate = predict_indices(validation)
            standardized_mae = float(
                np.mean(np.abs(estimate - targets[validation]) / target_scale)
            )
            record["validation_standardized_mae"] = standardized_mae
            if standardized_mae < best_mae - args.min_delta:
                best_mae = standardized_mae
                best_epoch = epoch
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                stale = 0
            else:
                stale += 1
            if stale >= args.patience:
                history.append(record)
                break
        history.append(record)
    if validation is not None and best_state is not None:
        model.load_state_dict(best_state)
    output = predict_indices(predict)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return output, history, int(best_epoch), int(parameter_count)


@torch.inference_mode()
def encode(model, x, ids, key):
    """Average embeddings of all chronological segments, without mixing runs."""
    n = len(frames(1200, key))
    parts = {1200: 4, 480: 2, 300: 1}[n]
    width = n // parts
    result = []
    for batch in np.array_split(ids, int(np.ceil(len(ids) * 4 * parts / 64))):
        v = np.stack(
            [x[i, r].T[frames(1200, key, i, r)] for i in batch for r in range(4)]
        )
        z = torch.zeros(
            len(batch) * 4 * parts, 320, 200, device=next(model.parameters()).device
        )
        v = standardize_view(v, 1)
        z[:, :width] = torch.from_numpy(v.reshape(-1, width, 200))
        result.append(model(z).reshape(len(batch), 4 * parts, -1).mean(1).cpu().numpy())
    return np.vstack(result)


def run(data, name, keys):
    epochs, batch, patience = {
        "cnn": (100, 16, 12),
        "bnt": (30, 8, 6),
        "bolt": (20, 16, 5),
        "varconet": (20, 64, 5),
    }[name]
    args = SimpleNamespace(
        device="auto",
        patience=patience,
        batch_size=batch,
        bolt_length=600,
        varconet_length=320,
        varconet_batch_size=64,
        dropout=0.3,
        learning_rate=0.0003,
        weight_decay=0.001,
        min_delta=0.0001,
        amp=name == "bnt",
        e2e_filters=16,
        e2n_filters=32,
        graph_dim=64,
        hidden_dim=64,
    )
    raw = matrices = None
    if name in ("bolt", "varconet"):
        raw = data.raw.transpose(0, 1, 3, 2)
    else:
        matrices = np.zeros((data.n, 200, 200), "f")
        a, b = np.triu_indices(200, 1)
        v = data.edges()
        matrices[:, a, b] = matrices[:, b, a] = (
            np.arctanh(v.clip(-0.999, 0.999)) if name == "cnn" else v
        )
    out = np.empty((5, len(keys), data.n, 3))
    history = []
    for r, f, i, j in splits(data):
        seed = 2027 + 1000 * r + f
        tr, va = next(
            GroupKFold(5, shuffle=True, random_state=seed).split(
                i, groups=data.groups[i]
            )
        )
        a, b = i[tr], i[va]
        if name == "varconet":
            ep = _train_varconet(raw, a, epochs, seed, args, validation=b)[3]
            model = _train_varconet(raw, i, ep, seed + 100000, args)[0].eval()
            ref = encode(model, raw, i, "full")
            query = encode(model, raw, j, "full")
            _, alphas = _varconet_krr(
                ref, query, data.cov, data.y, i, j, data.groups, seed
            )

            def norm(x):
                return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)

            sd = data.cov[i].std(0)
            sd[sd < 1e-6] = 1
            cv = (data.cov - data.cov[i].mean(0)) / sd
            cv /= np.sqrt(cv.shape[1])
            ref = norm(ref)
            K = ref @ ref.T + cv[i] @ cv[i].T
            mu = data.y[i].mean(0)
            dual = np.stack(
                [
                    KernelRidge(alpha=float(alpha), kernel="precomputed")
                    .fit(K, data.y[i, k] - mu[k])
                    .dual_coef_
                    for k, alpha in enumerate(alphas)
                ],
                1,
            )
            for k, key in enumerate(keys):
                z = query if not k else encode(model, raw, j, key)
                out[r - 301, k, j] = (norm(z) @ ref.T + cv[j] @ cv[i].T) @ dual + mu
        else:
            fit = _fit_hcp_brainnetcnn_once if name == "cnn" else train_model
            inputs = ([matrices] if name == "cnn" else [name, matrices, raw]) + [
                data.cov.astype("f"),
                data.y.astype("f"),
            ]
            ep = fit(*inputs, a, b, epochs, seed, args, validation=b)[2]
            out[r - 301, 0, j] = fit(*inputs, i, j, ep, seed + 100000, args)[0]
        history.append([r, f, ep])
    np.savez(data.out / (name + ".npz"), pred=out, labels=keys, epochs=history)
    return out


@torch.inference_mode()
def moment(data, weights):
    from momentfm import MOMENTPipeline

    if not weights or not weights.is_dir():
        raise ValueError("Provide a local MOMENT base directory")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MOMENTPipeline.from_pretrained(
        str(weights), model_kwargs={"task_name": "embedding"}
    )
    model.init()
    model.to(device).eval()
    mask = torch.ones(1, 512, dtype=torch.long, device=device)

    def embed(x):
        z = torch.tensor(x.T[None], device=device, dtype=torch.float32)
        return (
            model(x_enc=z, input_mask=mask, reduction="none")
            .embeddings.reshape(-1, 768)
            .mean(0)
            .cpu()
            .numpy()
        )

    return np.stack(
        [
            np.mean(
                [
                    embed(run[s : s + 512])
                    for run in data.runs(i)
                    for s in (0, 344, 688)
                ],
                0,
            )
            for i in range(data.n)
        ]
    )
