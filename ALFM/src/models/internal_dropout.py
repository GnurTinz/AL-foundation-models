"""Internal-encoder dropout for frozen foundation-model backbones (drop_alfa, Stage 0).

DropQuery applies dropout on the *final* feature vector. drop_alfa instead perturbs the
representation *inside* the frozen encoder: dropout is applied to internal transformer
block activations (attention output projection / MLP hidden units) with rate ``rho``,
while every weight stays frozen and every normalization layer stays in ``eval()`` mode.
The output dimensionality is therefore identical to the main (deterministic) embedding.

Two mechanisms are supported:

* ``native``: the backbone already contains ``nn.Dropout`` modules inside its blocks
  (e.g. DINOv2: ``attn.proj_drop`` and ``mlp.drop``) that are loaded with ``p=0``.
  Their ``p`` is set to ``rho`` and **only those modules** are switched to ``train()``.
* ``hook``: the backbone has no internal ``nn.Dropout`` modules (e.g. OpenCLIP ViT:
  ``nn.MultiheadAttention`` + ``Sequential(c_fc, gelu, c_proj)``). Forward hooks that
  apply ``F.dropout(p=rho)`` are registered on the MLP hidden activation and on the
  attention output of every block. Hooks are no-ops unless explicitly activated.

``auto`` resolves to ``native`` when internal ``nn.Dropout`` modules exist and falls back
to ``hook`` otherwise (or if the native modules turn out to be bypassed at runtime).
"""

import json
import logging
import os
import re
from contextlib import contextmanager
from typing import Any
from typing import Dict
from typing import Iterator
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn


_DROPOUT_TYPES = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)
_ACT_TYPES = (nn.GELU, nn.ReLU, nn.SiLU, nn.Mish)
_ACT_NAME_RE = re.compile(r"(gelu|relu|silu|swish|mish)", re.IGNORECASE)
_ATTN_NAMES = ("attn", "attention", "self_attn", "self_attention")
_MLP_NAMES = ("mlp", "ffn", "mlp_block", "feed_forward")
_BLOCK_LIST_NAMES = ("blocks", "resblocks", "layers", "layer")


# --------------------------------------------------------------------------- #
# Backbone introspection
# --------------------------------------------------------------------------- #
def find_transformer_blocks(encoder: nn.Module) -> List[Tuple[str, nn.Module]]:
    """Locate the transformer blocks of a ViT-style encoder.

    A block is any module whose class name ends with ``Block`` (DINOv2 ``Block`` /
    ``NestedTensorBlock``, OpenCLIP ``ResidualAttentionBlock``, timm ``Block``).
    Nested matches are ignored. If nothing matches, the children of a ``ModuleList`` /
    ``Sequential`` called ``blocks`` / ``resblocks`` / ``layers`` are used instead.
    """
    blocks: List[Tuple[str, nn.Module]] = []

    for name, module in encoder.named_modules():
        if not name or not type(module).__name__.endswith("Block"):
            continue
        if any(name.startswith(prefix + ".") for prefix, _ in blocks):
            continue  # nested inside an already detected block
        blocks.append((name, module))

    if blocks:
        return blocks

    for name, module in encoder.named_modules():
        leaf = name.split(".")[-1]
        if leaf in _BLOCK_LIST_NAMES and isinstance(module, (nn.ModuleList, nn.Sequential)):
            blocks.extend((f"{name}.{k}", child) for k, child in module.named_children())
            if blocks:
                return blocks

    return blocks


def _is_activation(module: nn.Module) -> bool:
    return isinstance(module, _ACT_TYPES) or bool(
        _ACT_NAME_RE.search(type(module).__name__)
    )


def _find_child(block: nn.Module, names: Sequence[str]) -> Optional[Tuple[str, nn.Module]]:
    for name in names:
        child = getattr(block, name, None)
        if isinstance(child, nn.Module):
            return name, child
    return None


# --------------------------------------------------------------------------- #
# Internal dropout controller
# --------------------------------------------------------------------------- #
class InternalEncoderDropout:
    """Toggle stochastic dropout *inside* a frozen encoder without touching weights.

    Args:
        encoder: the frozen backbone (e.g. DINOv2 ViT or ``open_clip.CLIP.visual``).
        rho: dropout probability applied to internal block activations.
        mode: ``"auto"`` | ``"native"`` | ``"hook"`` (see module docstring).
    """

    def __init__(self, encoder: nn.Module, rho: float, mode: str = "auto") -> None:
        if not 0.0 < rho < 1.0:
            raise ValueError(f"encoder_drop_rate must be in (0, 1), got {rho}")
        if mode not in ("auto", "native", "hook"):
            raise ValueError(f"Unknown internal dropout mode '{mode}'")

        self.encoder = encoder
        self.rho = float(rho)
        self.requested_mode = mode
        self._active = False
        self._hook_handles: List[torch.utils.hooks.RemovableHandle] = []
        self.hooked_modules: List[str] = []

        # freeze the encoder: no gradients, every module (incl. norms) in eval mode
        self.encoder.requires_grad_(False)
        self.encoder.eval()

        self.blocks = find_transformer_blocks(encoder)
        if not self.blocks:
            raise RuntimeError(
                "Could not locate transformer blocks inside the encoder; "
                "internal dropout cannot be applied."
            )

        # (qualified name, module, original p) for nn.Dropout modules inside blocks
        self.native: List[Tuple[str, nn.Module, float]] = [
            (f"{bname}.{name}", module, float(module.p))
            for bname, block in self.blocks
            for name, module in block.named_modules()
            if isinstance(module, _DROPOUT_TYPES)
        ]

        if mode == "native" and not self.native:
            raise RuntimeError("mode='native' requested but no internal nn.Dropout found")

        self.mode = "native" if (mode != "hook" and self.native) else "hook"

        if self.mode == "hook":
            self._register_hooks()

        logging.info(
            f"Internal encoder dropout: mode={self.mode}, rho={self.rho}, "
            + f"blocks={len(self.blocks)}, perturbed modules={len(self.perturbed_modules)}"
        )

    # ------------------------------------------------------------------ hooks
    def _dropout_hook(
        self, module: nn.Module, inputs: Tuple[Any, ...], output: Any
    ) -> Any:
        if not self._active:
            return None  # leave the output untouched

        if isinstance(output, tuple):  # e.g. nn.MultiheadAttention -> (out, weights)
            return (F.dropout(output[0], self.rho, training=True),) + output[1:]

        return F.dropout(output, self.rho, training=True)

    def _register_hooks(self) -> None:
        for bname, block in self.blocks:
            targets: List[Tuple[str, nn.Module]] = []

            # 1) MLP hidden activations (preferred) or, failing that, the MLP output
            mlp = _find_child(block, _MLP_NAMES)
            if mlp is not None:
                acts = [
                    (f"{mlp[0]}.{n}", m)
                    for n, m in mlp[1].named_modules()
                    if n and _is_activation(m)
                ]
                targets.extend(acts if acts else [mlp])

            # 2) attention output (before the residual addition)
            attn = _find_child(block, _ATTN_NAMES)
            if attn is None:
                attn = next(
                    (
                        (n, m)
                        for n, m in block.named_modules()
                        if isinstance(m, nn.MultiheadAttention)
                    ),
                    None,
                )
            if attn is not None:
                targets.append(attn)

            if not targets:
                logging.warning(f"No hookable internal activation found in '{bname}'")

            for name, module in targets:
                self._hook_handles.append(module.register_forward_hook(self._dropout_hook))
                self.hooked_modules.append(f"{bname}.{name}")

        if not self._hook_handles:
            raise RuntimeError("Could not register any internal dropout hook")

    def remove_hooks(self) -> None:
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles, self.hooked_modules = [], []

    def switch_to_hooks(self) -> None:
        """Fall back from native dropout modules to forward hooks."""
        self._set_active(False)
        if self.mode != "hook":
            self.mode = "hook"
            self._register_hooks()

    # ---------------------------------------------------------------- toggling
    @property
    def perturbed_modules(self) -> List[str]:
        if self.mode == "native":
            return [name for name, _, _ in self.native]
        return list(self.hooked_modules)

    def _set_active(self, flag: bool) -> None:
        self._active = flag

        if self.mode == "native":
            for _, module, p_orig in self.native:
                module.p = self.rho if flag else p_orig
                module.train(flag)  # ONLY the dropout modules change mode

    @contextmanager
    def active(self) -> Iterator[None]:
        """Context in which internal dropout is stochastic; restored on exit."""
        self._set_active(True)
        try:
            yield
        finally:
            self._set_active(False)

    def non_dropout_modules_in_eval(self) -> bool:
        """True if every non-dropout module (incl. all norm layers) is in eval mode."""
        native_ids = {id(m) for _, m, _ in self.native} if self.mode == "native" else set()
        return all(
            not m.training
            for m in self.encoder.modules()
            if id(m) not in native_ids
        )

    # --------------------------------------------------------------- sampling
    @torch.no_grad()
    def main_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Deterministic embedding with every dropout disabled."""
        self._set_active(False)
        return self.encoder(x).float()

    @torch.no_grad()
    def sample(self, x: torch.Tensor, m: int) -> torch.Tensor:
        """Run ``m`` independent stochastic passes -> tensor of shape (B, m, D)."""
        outputs = []

        with self.active():
            for _ in range(m):
                outputs.append(self.encoder(x).float())

        return torch.stack(outputs, dim=1)

    @torch.no_grad()
    def ensure_effective(self, x: torch.Tensor, tol: float = 0.0) -> None:
        """Check that internal dropout perturbs the output; fall back to hooks if not.

        Native ``nn.Dropout`` modules may be bypassed at runtime (e.g. fused kernels),
        in which case ``auto`` mode transparently switches to forward hooks.
        """
        z_main = self.main_embedding(x)
        z_drop = self.sample(x, 2)
        diff = (z_drop - z_main.unsqueeze(1)).norm(dim=-1)

        if bool((diff > tol).all()):
            return

        if self.mode == "native" and self.requested_mode == "auto":
            logging.warning(
                "Native internal dropout modules did not perturb the embedding; "
                + "falling back to forward hooks on block activations."
            )
            self.switch_to_hooks()
            z_drop = self.sample(x, 2)
            diff = (z_drop - z_main.unsqueeze(1)).norm(dim=-1)

            if bool((diff > tol).all()):
                return

        raise RuntimeError("Internal encoder dropout does not perturb the embeddings")


# --------------------------------------------------------------------------- #
# Lightning wrapper used for offline extraction
# --------------------------------------------------------------------------- #
class DropoutBackboneWrapper(pl.LightningModule):
    """Predict ``m`` internal-dropout embeddings per image with a frozen backbone."""

    def __init__(
        self, model: nn.Module, m: int, rho: float, mode: str = "auto", dtype: str = "float16"
    ) -> None:
        super().__init__()
        if m < 1:
            raise ValueError(f"drop_alfa_m must be >= 1, got {m}")

        self.model = model
        self.m = int(m)
        self.np_dtype = np.dtype(dtype)
        self.controller = InternalEncoderDropout(model, rho, mode)
        self._checked = False

    def predict_step(  # type: ignore[override]
        self, batch: Any, batch_idx: int, dataloader_idx: int = 0
    ) -> NDArray[Any]:
        x, _ = batch
        self.model.eval()  # norms etc. strictly in eval mode

        if not self._checked:
            self.controller.ensure_effective(x)
            self._checked = True

        z_drop = self.controller.sample(x, self.m)  # (B, m, D)
        return z_drop.cpu().numpy().astype(self.np_dtype)


class MemmapPredictionWriter(pl.callbacks.BasePredictionWriter):
    """Write (B, m, D) predictions into a memory-mapped ``.npy`` file (no RAM blow-up)."""

    def __init__(self, path: str, shape: Tuple[int, ...], dtype: str) -> None:
        super().__init__(write_interval="batch")
        self.path = path
        self.shape = tuple(int(s) for s in shape)
        self.dtype = np.dtype(dtype)
        self.array: Optional[np.memmap] = None
        self._offset = 0

    def setup(self, trainer: pl.Trainer, pl_module: pl.LightningModule, stage: str) -> None:
        if trainer.global_rank == 0:
            arr = np.lib.format.open_memmap(
                self.path, mode="w+", dtype=self.dtype, shape=self.shape
            )
            arr.flush()
            del arr

        trainer.strategy.barrier()
        self.array = np.load(self.path, mmap_mode="r+")

    def write_on_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        prediction: Any,
        batch_indices: Optional[Sequence[int]],
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        assert self.array is not None
        n = len(prediction)

        if batch_indices is None:  # sequential, single-device fallback
            batch_indices = list(range(self._offset, self._offset + n))

        self.array[np.asarray(batch_indices)] = prediction
        self._offset += n

    def close(self) -> None:
        if self.array is not None:
            self.array.flush()
            mmap_obj = getattr(self.array, "_mmap", None)
            if mmap_obj is not None:
                mmap_obj.close()
            del self.array
            self.array = None


# --------------------------------------------------------------------------- #
# Cache helpers (shared by extraction and the drop_alfa query strategy)
# --------------------------------------------------------------------------- #
def dropout_cache_paths(
    vector_file: str, m: int, rho: float, split: str = "train"
) -> Tuple[str, str]:
    """Return (``.npy`` path, ``.json`` metadata path) for a dropout-embedding cache.

    The cache lives next to the main HDF feature file
    ``{FEATURE_CACHE_DIR}/{dataset}/{model}.hdf`` and is tagged with m and rho, e.g.
    ``{FEATURE_CACHE_DIR}/cifar100/dino_vit_g14__internal_dropout_m5_rho0.2_train.npy``.
    """
    stem = f"{os.path.splitext(vector_file)[0]}__internal_dropout_m{int(m)}_rho{float(rho):g}_{split}"
    return f"{stem}.npy", f"{stem}.json"


def dropout_cache_complete(vector_file: str, m: int, rho: float, split: str = "train") -> bool:
    npy_path, meta_path = dropout_cache_paths(vector_file, m, rho, split)

    if not (os.path.isfile(npy_path) and os.path.isfile(meta_path)):
        return False

    with open(meta_path) as fh:
        return bool(json.load(fh).get("complete", False))


def write_dropout_metadata(meta_path: str, meta: Dict[str, Any]) -> None:
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)


def load_dropout_features(
    vector_file: str,
    m: int,
    rho: float,
    expected_shape: Optional[Tuple[int, int]] = None,
    split: str = "train",
) -> np.memmap:
    """Memory-map cached internal-dropout embeddings of shape (N, m, D)."""
    npy_path, meta_path = dropout_cache_paths(vector_file, m, rho, split)

    if not dropout_cache_complete(vector_file, m, rho, split):
        raise FileNotFoundError(
            f"Internal-dropout embeddings not found (or incomplete): '{npy_path}'. "
            + "Run feature extraction with dropout_features.enable=true "
            + f"dropout_features.drop_alfa_m={m} dropout_features.encoder_drop_rate={rho}"
        )

    features = np.load(npy_path, mmap_mode="r")

    if features.ndim != 3 or features.shape[1] != m:
        raise ValueError(f"Unexpected dropout feature shape {features.shape} (m={m})")

    if expected_shape is not None and (
        features.shape[0] != expected_shape[0] or features.shape[2] != expected_shape[1]
    ):
        raise ValueError(
            f"Dropout features {features.shape} do not match main features "
            + f"(N={expected_shape[0]}, D={expected_shape[1]})"
        )

    return features
