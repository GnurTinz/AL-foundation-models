"""Verification tests for the drop_alfa active learning strategy.

Run from the repository root:
    python -m pytest tests/test_drop_alfa.py -v -s
"""

import functools
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
import torch.nn.functional as F
import torchmetrics
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.utils.data import Dataset


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ALFM.src.classifiers.linear_classifier import LinearClassifier  # noqa: E402
from ALFM.src.clustering.kmeans import select_unique_nearest_to_centroids  # noqa: E402
from ALFM.src.models.internal_dropout import InternalEncoderDropout  # noqa: E402
from ALFM.src.models.internal_dropout import dropout_cache_paths  # noqa: E402
from ALFM.src.models.internal_dropout import load_dropout_features  # noqa: E402
from ALFM.src.models.internal_dropout import write_dropout_metadata  # noqa: E402
from ALFM.src.query_strategies.drop_alfa import DropAlfa  # noqa: E402
from ALFM.src.query_strategies.drop_alfa import compute_alpha_star  # noqa: E402
from ALFM.src.query_strategies.drop_alfa import mix_features  # noqa: E402
from ALFM.src.query_strategies.registry import QueryType  # noqa: E402


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DINO_HUB = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
DINO_CKPT = Path(torch.hub.get_dir()) / "checkpoints" / "dinov2_vits14_pretrain.pth"
M = 4
RHO = 0.2


# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #
def load_dinov2_vits14() -> torch.nn.Module:
    if not (DINO_HUB.is_dir() and DINO_CKPT.is_file()):
        pytest.skip("DINOv2 ViT-S/14 not available in the local torch hub cache")
    return torch.hub.load(str(DINO_HUB), "dinov2_vits14", source="local", pretrained=True)


def load_openclip_b16() -> torch.nn.Module:
    open_clip = pytest.importorskip("open_clip")
    # architecture only (random init): we only test the internal dropout mechanics
    return open_clip.create_model("ViT-B-16", pretrained=None).visual


def check_internal_dropout(encoder: torch.nn.Module, mode: str, expected_mode: str):
    torch.manual_seed(0)
    encoder = encoder.to(DEVICE)
    x = torch.randn(3, 3, 224, 224, device=DEVICE)

    with torch.no_grad():
        encoder.eval()
        z_ref = encoder(x).float()

    weights_before = {k: v.clone() for k, v in encoder.state_dict().items()}
    ctrl = InternalEncoderDropout(encoder, RHO, mode)
    assert ctrl.mode == expected_mode, ctrl.mode
    assert all(not p.requires_grad for p in encoder.parameters())

    z_main = ctrl.main_embedding(x)
    torch.testing.assert_close(z_main, z_ref)  # disabled dropout == plain eval forward

    with ctrl.active():
        # only internal dropout modules may be in train mode; all norms in eval
        assert ctrl.non_dropout_modules_in_eval()
        norms = [
            m for m in encoder.modules()
            if isinstance(m, (torch.nn.LayerNorm, torch.nn.modules.batchnorm._BatchNorm))
        ]
        assert norms and all(not m.training for m in norms)

    z_drop = ctrl.sample(x, M)
    B, D = z_main.shape
    assert z_drop.shape == (B, M, D)
    assert torch.isfinite(z_drop).all()

    diff = (z_drop - z_main.unsqueeze(1)).norm(dim=-1)  # (B, M)
    assert (diff > 0).all(), diff

    for k1 in range(M):
        for k2 in range(k1 + 1, M):
            assert (z_drop[:, k1] - z_drop[:, k2]).norm(dim=-1).min() > 0

    # after sampling: deterministic again, weights untouched, all modules in eval
    torch.testing.assert_close(ctrl.main_embedding(x), z_ref)
    assert all(not m.training for m in encoder.modules())
    for k, v in encoder.state_dict().items():
        assert torch.equal(v, weights_before[k]), k

    rel = (diff / z_main.norm(dim=-1, keepdim=True)).mean().item()
    print(f"\n[{type(encoder).__name__}] mode={ctrl.mode} perturbed={len(ctrl.perturbed_modules)} "
          f"e.g. {ctrl.perturbed_modules[:3]} | mean ||z^(k)-z||/||z|| = {rel:.4f}")
    return ctrl


class FakeWrapper:
    """Minimal stand-in for ClassifierWrapper using the *real* classifier code path."""

    def __init__(self, classifier: LinearClassifier) -> None:
        self.classifier = classifier
        self.trainer_cfg = SimpleNamespace(precision="32")

    def get_alpha_grad(self, features):
        self.classifier.eval()
        self.classifier.set_pred_mode(["probs", "embed", "grad"])
        self.classifier.set_dropout(False)
        out = self.classifier.predict_step((torch.from_numpy(features), None), 0)
        return out["probs"], out["embed"], out["grad"]


def make_classifier(D: int, C: int, seed: int = 0) -> LinearClassifier:
    torch.manual_seed(seed)
    metric = torchmetrics.Accuracy(task="multiclass", num_classes=C)
    clf = LinearClassifier(
        D, num_classes=C, dropout_p=0.75, lr=1e-2, weight_decay=1e-2, metrics=[metric]
    )
    with torch.no_grad():  # non-trivial BatchNorm running statistics
        clf.feature_extractor.running_mean.normal_()
        clf.feature_extractor.running_var.uniform_(0.5, 2.0)
    return clf.eval()


def synthetic_pool(N=600, D=32, C=5, noise=0.5, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(C, D)) * 3
    y = rng.integers(C, size=N)
    x = (centers[y] + rng.normal(size=(N, D))).astype(np.float32)
    z_drop = (x[:, None, :] + noise * rng.normal(size=(N, M, D))).astype(np.float16)
    return x, y.reshape(-1, 1).astype(np.int64), z_drop


# --------------------------------------------------------------------------- #
# 1. Encoder dropout actually perturbs representations
# --------------------------------------------------------------------------- #
def test_internal_dropout_dinov2_native():
    ctrl = check_internal_dropout(load_dinov2_vits14(), "auto", "native")
    # DINOv2 internal dropouts live inside the blocks (attn.proj_drop / mlp.drop)
    assert all(".attn.proj_drop" in n or ".mlp.drop" in n for n in ctrl.perturbed_modules)


def test_internal_dropout_dinov2_hooks():
    check_internal_dropout(load_dinov2_vits14(), "hook", "hook")


def test_internal_dropout_openclip_auto():
    encoder = load_openclip_b16()
    has_native = any(
        isinstance(m, torch.nn.Dropout)
        for name, m in encoder.named_modules()
        if "resblocks" in name
    )
    check_internal_dropout(encoder, "auto", "native" if has_native else "hook")


def test_internal_dropout_openclip_hooks():
    ctrl = check_internal_dropout(load_openclip_b16(), "hook", "hook")
    ctrl.remove_hooks()


class ImageDataset(Dataset):
    def __init__(self, n: int) -> None:
        g = torch.Generator().manual_seed(0)
        self.x = torch.randn(n, 3, 224, 224, generator=g)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], i % 10


def test_extract_dropout_features_cache(monkeypatch):
    """Stage 0 extraction: memmap cache (N, m, D), metadata, skip & overwrite."""
    import ALFM.src.run.feature_extraction as fe_mod

    encoder = load_dinov2_vits14()
    calls = {"n": 0}

    def fake_create_model(model_type, cache_dir):
        calls["n"] += 1
        return encoder, None

    monkeypatch.setattr(fe_mod, "create_model", fake_create_model)
    monkeypatch.setattr(fe_mod, "create_dataset", lambda *a, **k: ImageDataset(10))

    dataset_cfg = OmegaConf.create({"name": "cifar10", "num_classes": 10})
    model_cfg = OmegaConf.create({"name": "dino_vit_S14", "num_features": 384})
    drop_cfg = OmegaConf.create({
        "enable": True, "drop_alfa_m": M, "encoder_drop_rate": RHO, "mode": "auto",
        "dtype": "float16", "overwrite": False, "seed": 0,
    })
    trainer_cfg = OmegaConf.create({
        "_target_": "pytorch_lightning.Trainer", "accelerator": "auto", "devices": 1,
        "logger": False, "precision": "32",
    })
    loader = functools.partial(DataLoader, batch_size=4, shuffle=False, num_workers=0)

    with tempfile.TemporaryDirectory() as feature_dir:
        args = (dataset_cfg, model_cfg, drop_cfg, "unused", "unused", feature_dir, loader, trainer_cfg)
        fe_mod.extract_dropout_features(*args)

        vector_file = os.path.join(feature_dir, "cifar10", "dino_vit_S14.hdf")
        npy_path, meta_path = dropout_cache_paths(vector_file, M, RHO)
        feats = load_dropout_features(vector_file, M, RHO, expected_shape=(10, 384))
        meta = json.load(open(meta_path))

        assert feats.shape == (10, M, 384) and feats.dtype == np.float16
        assert np.isfinite(feats).all() and meta["complete"] and meta["mode"] == "native"
        assert not np.allclose(feats[:, 0], feats[:, 1])  # branches differ

        fe_mod.extract_dropout_features(*args)  # cache hit -> skipped
        assert calls["n"] == 1

        drop_cfg.overwrite = True
        del feats
        fe_mod.extract_dropout_features(*args)  # forced re-extraction
        assert calls["n"] == 2
        print(f"\ncache: {os.path.basename(npy_path)} meta={meta['shape']} mode={meta['mode']}")


# --------------------------------------------------------------------------- #
# 2. Gradient equivalence and no algebraic cancellation in alpha*
# --------------------------------------------------------------------------- #
def test_gradient_matches_closed_form():
    D, C = 32, 5
    clf = make_classifier(D, C)
    x, _, _ = synthetic_pool(N=64, D=D, C=C)
    probs, z, g = FakeWrapper(clf).get_alpha_grad(x)

    y = probs.argmax(dim=1)
    W = clf.linear.weight.detach()
    g_closed = (probs - F.one_hot(y, C).float()) @ W  # W^T (softmax - e_y)
    torch.testing.assert_close(g, g_closed, rtol=1e-5, atol=1e-6)


def test_alpha_star_properties():
    torch.manual_seed(0)
    B, D = 16, 64
    z = torch.randn(B, D)
    g = torch.randn(B, D)
    z_drop = z.unsqueeze(1) + 0.3 * torch.randn(B, M, D)
    z_drop[:, :, :8] = z.unsqueeze(1)[:, :, :8]  # exact zeros in Delta
    z_drop[:, :, 8:12] = z.unsqueeze(1)[:, :, 8:12] + 1e-9  # |Delta| <= delta

    for eps in (0.2 / np.sqrt(D), 1.0, 1e3):
        alpha = compute_alpha_star(z, z_drop, g, eps)
        assert torch.isfinite(alpha).all()
        assert (alpha >= 0).all() and (alpha < 1).all()
        assert (alpha[:, :, :12] == 0).all()  # zero-guard

    alpha = compute_alpha_star(z, z_drop, g, 1.0)
    upd = mix_features(z, z_drop, alpha) - z.unsqueeze(1)
    direction = F.normalize(upd, dim=-1)
    cos = torch.einsum("bkd,bjd->bkj", direction, direction)
    off_diag = cos[:, ~torch.eye(M, dtype=torch.bool)]
    assert off_diag.max() < 1 - 1e-3, off_diag.max()  # branches are NOT collapsed

    # sanity: without clamping, Delta cancels and all branches collapse onto g
    diff = z_drop - z.unsqueeze(1)
    valid = diff.abs() > 1e-8
    alpha_raw = torch.where(
        valid, diff.norm(dim=-1, keepdim=True) * g.unsqueeze(1) / torch.where(valid, diff, 1), 0
    )
    upd_raw = F.normalize(alpha_raw * diff, dim=-1)
    cos_raw = torch.einsum("bkd,bjd->bkj", upd_raw, upd_raw)
    assert cos_raw.min() > 0.9  # (near-)identical directions -> clamping is essential
    print(f"\nmax off-diag cosine: clamped={off_diag.max():.4f} | unclamped min={cos_raw.min():.4f}")


# --------------------------------------------------------------------------- #
# 3. Selection invariants
# --------------------------------------------------------------------------- #
def build_sampler(eps, labeled_frac=0.1, noise=2.0, seed=0):
    x, y, z_drop = synthetic_pool(noise=noise, seed=seed)
    clf = make_classifier(x.shape[1], 5, seed)
    sampler = DropAlfa(
        drop_alfa_m=M, encoder_drop_rate=RHO, alpha_eps=eps, batch_size=128,
        drop_features=z_drop, features=x, labels=y, init_sampler=None,
    )
    rng = np.random.default_rng(seed)
    labeled = np.zeros(len(x), dtype=bool)
    labeled[rng.choice(len(x), int(labeled_frac * len(x)), replace=False)] = True
    sampler.update_state(1, labeled, FakeWrapper(clf))
    return sampler, labeled


def assert_valid_selection(mask, labeled, B):
    assert mask.dtype == bool and mask.sum() == B  # exactly B unique indices
    assert not (mask & labeled).any()  # strictly inside D_u


def test_selection_enough_candidates():
    np.random.seed(0)
    sampler, labeled = build_sampler(eps=1e3)
    B = 20
    mask = sampler.query(B)
    assert_valid_selection(mask, labeled, B)
    assert sampler.meta_data["num_candidates"] >= B
    assert sampler.meta_data["num_fallback"] == 0
    print(f"\n|I|>=B: {sampler.meta_data}")


def test_selection_fallback_no_candidates():
    np.random.seed(0)
    sampler, labeled = build_sampler(eps=0.0)  # alpha* = 0 -> no flips -> |I| = 0
    B = 25
    mask = sampler.query(B)
    assert_valid_selection(mask, labeled, B)
    assert sampler.meta_data["num_candidates"] == 0
    assert sampler.meta_data["num_fallback"] == B


def test_selection_fallback_partial():
    np.random.seed(0)
    sampler, labeled = build_sampler(eps=0.05, noise=1.0)
    unl = np.flatnonzero(~labeled)
    probs, z_u, g = sampler.model.get_alpha_grad(sampler.features[unl])
    flips = sampler._get_candidates(unl, z_u, g, probs.argmax(dim=1))
    n_cand = int(flips.sum())
    assert 0 < n_cand < len(unl) - 10, n_cand

    B = n_cand + 7
    mask = sampler.query(B)
    assert_valid_selection(mask, labeled, B)
    assert mask[unl[flips.numpy()]].all()  # every candidate is selected
    assert sampler.meta_data["num_fallback"] == 7
    print(f"\n0<|I|<B: {sampler.meta_data}")


def test_selection_is_reproducible():
    masks = []
    for _ in range(2):
        np.random.seed(123)
        torch.manual_seed(123)
        sampler, _ = build_sampler(eps=1e3)
        masks.append(sampler.query(15))
    assert np.array_equal(*masks)


def test_unique_nearest_handles_collisions():
    np.random.seed(0)
    torch.manual_seed(0)
    base = np.random.default_rng(0).normal(size=(10, 8)).astype(np.float32)
    feats = np.repeat(base, 5, axis=0)  # heavy duplication -> collisions likely
    for k in (5, 10, 20, 50):
        sel = select_unique_nearest_to_centroids(feats, k)
        assert len(sel) == k and len(torch.unique(sel)) == k
        assert int(sel.min()) >= 0 and int(sel.max()) < len(feats)


def test_registry_unchanged():
    names = {q.name for q in QueryType}
    assert {"random", "uncertainty", "entropy", "margins", "coreset", "bald",
            "powerbald", "badge", "probcover", "alfamix", "typiclust",
            "dropout", "drop_alfa"} <= names


# --------------------------------------------------------------------------- #
# 4. End-to-end dry run through the real AL loop (Hydra config + Lightning)
# --------------------------------------------------------------------------- #
def make_feature_files(tmp: Path, D=384, C=10, n_train=1500, n_test=300, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(C, D)).astype(np.float32) * 0.6

    def split(n):
        y = rng.integers(C, size=n)
        return (centers[y] + rng.normal(size=(n, D))).astype(np.float32), y.reshape(-1, 1)

    (tmp / "cifar10").mkdir(parents=True, exist_ok=True)
    vector_file = str(tmp / "cifar10" / "dino_vit_S14.hdf")
    train_x, train_y = split(n_train)
    test_x, test_y = split(n_test)

    with h5py.File(vector_file, "w") as fh:
        fh.create_dataset("train/features", data=train_x)
        fh.create_dataset("train/labels", data=train_y)
        fh.create_dataset("test/features", data=test_x)
        fh.create_dataset("test/labels", data=test_y)

    npy_path, meta_path = dropout_cache_paths(vector_file, M, RHO)
    z_drop = train_x[:, None] + 0.3 * rng.normal(size=(n_train, M, D))
    np.save(npy_path, z_drop.astype(np.float16))
    write_dropout_metadata(meta_path, {"complete": True, "shape": list(z_drop.shape)})
    return vector_file


@pytest.mark.parametrize("strategy", ["drop_alfa", "random"])
def test_end_to_end_al_loop(strategy):
    from hydra import compose
    from hydra import initialize_config_dir

    from ALFM.src.run.al_train import al_train

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        vector_file = make_feature_files(tmp)
        overrides = [
            f"query_strategy={strategy}", "model=dino_vit_S14", "dataset=cifar10",
            "iterations.n=3", "budget.init=2", "budget.step=2", "seed=1",
            "trainer.max_epochs=30", "trainer.precision=16-mixed" if DEVICE == "cuda" else "trainer.precision=32",
            f"trainer.default_root_dir={(tmp / 'ckpt').as_posix()}",
            "dataloader.num_workers=0", "force_exp=true",
        ]
        if strategy == "drop_alfa":
            overrides += [f"query_strategy.params.drop_alfa_m={M}",
                          f"query_strategy.params.encoder_drop_rate={RHO}"]

        with initialize_config_dir(str(REPO_ROOT / "ALFM" / "conf"), version_base="1.1"):
            cfg = compose("al_train.yaml", overrides=overrides)

        assert cfg.init_strategy.name == "random_init"
        al_train(vector_file, str(tmp / "logs"), cfg)

        csv_dir = tmp / "logs" / "results" / "cifar10" / "dino_vit_S14"
        results = [p for p in csv_dir.glob("*.csv") if not p.name.endswith("_query.csv")]
        assert len(results) == 1
        rows = results[0].read_text().strip().splitlines()
        assert len(rows) == 1 + 3  # header + 3 AL rounds
        print(f"\n[{strategy}] results:\n" + "\n".join(r[:80] for r in rows))

        if strategy == "drop_alfa":
            diag = next(csv_dir.glob("*_query.csv")).read_text().strip().splitlines()
            assert len(diag) == 1 + 2  # header + 2 queries
            print("query diagnostics:\n" + "\n".join(diag))

