import torch
import torch.nn as nn


class GatedContinuumMemory(nn.Module):
    """
    CPU-friendly continuum memory adapter for tabular IDS.

    HOPE/Nested Learning mapping:
    - stable MLP weights are the slow path;
    - low-rank adapters are fast trainable paths;
    - EMA buffers approximate medium/fast/slow context memories;
    - gates, timescale mixing, and adaptive step sizes approximate self-modulation.

    This is intentionally a HOPE-inspired tabular approximation, not the exact
    self-referential Titans + CMS sequence module from the paper.
    """

    def __init__(
        self,
        dim: int,
        fast_rank: int = 32,
        dropout: float = 0.1,
        memory_decays: tuple[float, ...] = (0.60, 0.90, 0.98),
        memory_update_freqs: tuple[int, ...] = (1, 2, 8),
        use_fast_memory: bool = True,
        use_multitimescale_memory: bool = True,
        use_self_modulation: bool = True,
        enable_memory_updates: bool = True,
    ):
        super().__init__()
        if len(memory_decays) != len(memory_update_freqs):
            raise ValueError("memory_decays and memory_update_freqs must have the same length.")

        if not use_multitimescale_memory:
            mid = min(1, len(memory_decays) - 1)
            memory_decays = (memory_decays[mid],)
            memory_update_freqs = (1,)

        self.num_timescales = len(memory_decays)
        self.memory_decays = tuple(float(x) for x in memory_decays)
        self.memory_update_freqs = tuple(max(int(x), 1) for x in memory_update_freqs)
        self.use_fast_memory = use_fast_memory
        self.use_self_modulation = use_self_modulation
        self.memory_updates_enabled = enable_memory_updates

        rank = max(1, min(int(fast_rank), dim))
        self.fast_down = nn.ModuleList([nn.Linear(dim, rank) for _ in range(self.num_timescales)])
        self.fast_up = nn.ModuleList([nn.Linear(rank, dim) for _ in range(self.num_timescales)])

        if use_self_modulation:
            self.gates = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(dim * 2, dim),
                        nn.GELU(),
                        nn.Linear(dim, dim),
                        nn.Sigmoid(),
                    )
                    for _ in range(self.num_timescales)
                ]
            )
            self.adaptive_step = nn.Sequential(
                nn.Linear(dim * 2, dim),
                nn.GELU(),
                nn.Linear(dim, dim),
                nn.Sigmoid(),
            )
            self.timescale_mixer = nn.Sequential(
                nn.Linear(dim * 2, dim),
                nn.GELU(),
                nn.Linear(dim, self.num_timescales),
            )
        else:
            self.static_timescale_logits = nn.Parameter(torch.zeros(self.num_timescales))

        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("step_count", torch.zeros((), dtype=torch.long), persistent=False)
        for i in range(self.num_timescales):
            self.register_buffer(f"memory_{i}", torch.zeros(dim), persistent=True)

    def reset_memory(self) -> None:
        self.step_count.zero_()
        for i in range(self.num_timescales):
            getattr(self, f"memory_{i}").zero_()

    @torch.no_grad()
    def _update_memory(self, x: torch.Tensor) -> None:
        if not self.memory_updates_enabled:
            return
        batch_summary = x.detach().mean(dim=0)
        step = int(self.step_count.item())
        for i, decay in enumerate(self.memory_decays):
            if step % self.memory_update_freqs[i] == 0:
                memory = getattr(self, f"memory_{i}")
                memory.mul_(decay).add_((1.0 - decay) * batch_summary)
        self.step_count.add_(1)

    def _memory_stack(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        memory_stack = torch.stack([getattr(self, f"memory_{i}") for i in range(self.num_timescales)], dim=0)
        avg_memory = memory_stack.mean(dim=0).unsqueeze(0).expand_as(x)
        return memory_stack, avg_memory

    def forward(self, x: torch.Tensor, update_memory: bool | None = None) -> torch.Tensor:
        if update_memory is None:
            update_memory = self.training

        memory_stack, avg_memory = self._memory_stack(x)

        if self.use_fast_memory:
            if self.use_self_modulation:
                timescale_logits = self.timescale_mixer(torch.cat([x, avg_memory], dim=-1))
                timescale_weights = torch.softmax(timescale_logits, dim=-1)
                step = self.adaptive_step(torch.cat([x, avg_memory], dim=-1))
            else:
                timescale_weights = torch.softmax(self.static_timescale_logits, dim=0).view(1, -1).expand(
                    x.size(0), -1
                )
                step = torch.ones_like(x)

            total_fast = torch.zeros_like(x)
            for i in range(self.num_timescales):
                memory = memory_stack[i].unsqueeze(0).expand_as(x)
                mixed = x + memory
                fast = self.fast_up[i](torch.tanh(self.fast_down[i](mixed)))
                if self.use_self_modulation:
                    gate = self.gates[i](torch.cat([x, memory], dim=-1))
                else:
                    gate = torch.ones_like(x)
                total_fast = total_fast + timescale_weights[:, i : i + 1] * gate * fast
            out = x + self.dropout(step * total_fast)
        else:
            out = x

        if update_memory:
            self._update_memory(x)
        return self.norm(out)


class HopeBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        dropout: float,
        fast_rank: int,
        memory_decays: tuple[float, ...],
        memory_update_freqs: tuple[int, ...],
        use_fast_memory: bool,
        use_multitimescale_memory: bool,
        use_self_modulation: bool,
        enable_memory_updates: bool,
    ):
        super().__init__()
        self.ff = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.memory = GatedContinuumMemory(
            dim,
            fast_rank=fast_rank,
            dropout=dropout,
            memory_decays=memory_decays,
            memory_update_freqs=memory_update_freqs,
            use_fast_memory=use_fast_memory,
            use_multitimescale_memory=use_multitimescale_memory,
            use_self_modulation=use_self_modulation,
            enable_memory_updates=enable_memory_updates,
        )

    def forward(self, x: torch.Tensor, update_memory: bool | None = None) -> torch.Tensor:
        return self.memory(self.ff(x), update_memory=update_memory)


class HopeTabularNet(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        depth: int = 2,
        dropout: float = 0.10,
        fast_rank: int = 32,
        memory_decays: tuple[float, ...] = (0.60, 0.90, 0.98),
        memory_update_freqs: tuple[int, ...] = (1, 2, 8),
        use_fast_memory: bool = True,
        use_multitimescale_memory: bool = True,
        use_self_modulation: bool = True,
        enable_memory_updates: bool = True,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.blocks = nn.ModuleList(
            [
                HopeBlock(
                    hidden_dim,
                    dropout=dropout,
                    fast_rank=fast_rank,
                    memory_decays=memory_decays,
                    memory_update_freqs=memory_update_freqs,
                    use_fast_memory=use_fast_memory,
                    use_multitimescale_memory=use_multitimescale_memory,
                    use_self_modulation=use_self_modulation,
                    enable_memory_updates=enable_memory_updates,
                )
                for _ in range(depth)
            ]
        )
        self.head = nn.Linear(hidden_dim, 1)

    def reset_memory(self) -> None:
        for module in self.modules():
            if isinstance(module, GatedContinuumMemory):
                module.reset_memory()

    def set_memory_updates(self, enabled: bool) -> None:
        for module in self.modules():
            if isinstance(module, GatedContinuumMemory):
                module.memory_updates_enabled = enabled

    def forward(self, x: torch.Tensor, update_memory: bool | None = None) -> torch.Tensor:
        h = self.input_proj(x)
        for block in self.blocks:
            h = h + block(h, update_memory=update_memory)
        return self.head(h).squeeze(-1)


class MLPBaseline(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        depth: int = 2,
        dropout: float = 0.10,
    ):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        ]
        for _ in range(max(depth - 1, 0)):
            layers.extend(
                [
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.LayerNorm(hidden_dim),
                ]
            )
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, update_memory: bool | None = None) -> torch.Tensor:
        del update_memory
        return self.head(self.net(x)).squeeze(-1)
