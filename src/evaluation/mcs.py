import numpy as np
from typing import List, Set


class ModelConfidenceSet:
    """
    Hansen-Lunde-Nason (2011) Model Confidence Set.
    Uses T_max elimination statistic with moving-block bootstrap.
    Custom implementation -- Context7 found no library equivalent in standard Python packages.
    Reference: Hansen, Lunde, Nason (2011), Rev. Econ. Stud.
    """

    def __init__(
        self,
        alpha: float = 0.10,
        B: int = 10000,
        block_size: int = 22,
        seed: int = 42
    ):
        self.alpha = alpha
        self.B = B
        self.block_size = block_size
        self.seed = seed
        self.surviving_models: List[str] = []

    def fit(self, losses: np.ndarray, model_names: List[str]) -> List[str]:
        """
        Run MCS procedure.
        losses: (T, M) array of losses, rows=dates, cols=models.
        model_names: list of M model names.
        Returns list of surviving model names.
        """
        rng = np.random.default_rng(self.seed)
        T, M = losses.shape
        active = list(range(M))

        while len(active) > 1:
            # Compute relative losses: d_{ij} = L_i - L_j
            d_bar = {}
            for i in active:
                d_bar[i] = np.nanmean(losses[:, i]) - np.nanmean(losses[:, active].mean(axis=1))

            # T_max statistic: max_i |d_bar_i / se_i|
            t_stats = {}
            for i in active:
                d_i = losses[:, i] - losses[:, active].mean(axis=1)
                se_i = self._bootstrap_se(d_i, rng)
                t_stats[i] = abs(d_bar[i]) / max(se_i, 1e-15)

            t_max_obs = max(t_stats.values())
            worst_model = max(t_stats, key=lambda x: t_stats[x])

            # Bootstrap critical value
            t_max_boot = self._bootstrap_t_max(losses[:, active], active, rng)
            cv = np.percentile(t_max_boot, (1 - self.alpha) * 100)

            if t_max_obs <= cv:
                break  # All remaining models survive

            active.remove(worst_model)

        self.surviving_models = [model_names[i] for i in active]
        return self.surviving_models

    def _bootstrap_se(self, d: np.ndarray, rng: np.random.Generator) -> float:
        """Moving-block bootstrap standard error."""
        T = len(d)
        n_blocks = max(1, T // self.block_size)
        boot_means = np.zeros(min(self.B, 1000))  # Reduced for SE estimation
        for b in range(len(boot_means)):
            starts = rng.integers(0, max(1, T - self.block_size + 1), size=n_blocks)
            boot_sample = np.concatenate([d[s:s+self.block_size] for s in starts])[:T]
            boot_means[b] = boot_sample.mean()
        return float(np.std(boot_means))

    def _bootstrap_t_max(self, loss_matrix: np.ndarray, active: List[int], rng: np.random.Generator) -> np.ndarray:
        """Bootstrap distribution of T_max under H0."""
        T = len(loss_matrix)
        M_active = len(active)
        t_max_dist = np.zeros(self.B)
        d_matrix = loss_matrix - loss_matrix.mean(axis=1, keepdims=True)
        for b in range(self.B):
            n_blocks = max(1, T // self.block_size)
            starts = rng.integers(0, max(1, T - self.block_size + 1), size=n_blocks)
            boot_idx = np.concatenate([np.arange(s, min(s + self.block_size, T)) for s in starts])[:T]
            boot_d = d_matrix[boot_idx]
            boot_means = boot_d.mean(axis=0)
            # Bootstrap t-stats
            t_vals = []
            for k in range(M_active):
                se = float(np.std(boot_d[:, k])) / np.sqrt(T)
                t_vals.append(abs(boot_means[k]) / max(se, 1e-15))
            t_max_dist[b] = max(t_vals)
        return t_max_dist
