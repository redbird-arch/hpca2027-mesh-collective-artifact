from __future__ import annotations

from collections.abc import Iterable
from dataclasses import fields as dc_fields
from pathlib import Path

from .tasks import Compute, Multicast, P2P, TaskLike, Wait


class TaskGraph:
    def __init__(self, topology) -> None:
        self.topology = topology
        self._tasks: list[TaskLike] = []
        self._by_id: dict[int, TaskLike] = {}
        self._next_id = 0

    @property
    def tasks(self) -> tuple[TaskLike, ...]:
        return tuple(self._tasks)

    # ------------------------------------------------------------------
    # Access an existing task

    def get(self, task_id: int) -> TaskLike:
        """Return the live Task instance for ``task_id``.

        Mutate fields on the returned object directly (e.g.
        ``g.get(tid).deps.add(other)``). For validated dependency edits
        use ``add_dep``/``remove_dep``/``replace_deps``.
        """
        try:
            return self._by_id[task_id]
        except KeyError:
            raise KeyError(f"unknown task_id {task_id}") from None

    def __getitem__(self, task_id: int) -> TaskLike:
        return self.get(task_id)

    def __contains__(self, task_id: object) -> bool:
        return task_id in self._by_id

    # ------------------------------------------------------------------
    # Dependency mutation (validated)

    def add_dep(self, task_id: int, dep_id: int) -> None:
        """Add ``dep_id`` to ``task_id``'s deps. Rejects unknown and self-deps."""
        task = self.get(task_id)
        if dep_id == task_id:
            raise ValueError(f"task {task_id} cannot depend on itself")
        if dep_id not in self._by_id:
            raise ValueError(f"unknown dependency task_id {dep_id}")
        task.deps.add(dep_id)

    def remove_dep(self, task_id: int, dep_id: int) -> None:
        """Remove ``dep_id`` from ``task_id``'s deps. Silent if not present."""
        self.get(task_id).deps.discard(dep_id)

    def replace_deps(self, task_id: int, deps: Iterable[int]) -> None:
        """Replace ``task_id``'s deps. Rejects unknown ids and self-deps."""
        task = self.get(task_id)
        new_deps = set(deps)
        if task_id in new_deps:
            raise ValueError(f"task {task_id} cannot depend on itself")
        missing = sorted(d for d in new_deps if d not in self._by_id)
        if missing:
            raise ValueError(f"unknown dependency task_id(s): {missing}")
        task.deps = new_deps

    # ------------------------------------------------------------------
    # Generic field setters

    def update(self, task_id: int, /, **changes) -> None:
        """Set one or more fields on ``task_id``.

        Each kwarg name must be an existing field of the task's dataclass.
        ``task_id`` cannot be changed. ``deps`` goes through ``replace_deps``
        so it stays validated; other fields are assigned directly without
        further checks (caller responsibility).
        """
        task = self.get(task_id)
        if not changes:
            return
        allowed = {f.name for f in dc_fields(task)} - {"task_id"}
        unknown = sorted(set(changes) - allowed)
        if unknown:
            raise ValueError(
                f"task {task_id} ({type(task).__name__}) has no field(s): {unknown}"
            )
        if "deps" in changes:
            self.replace_deps(task_id, changes.pop("deps"))
        for key, value in changes.items():
            setattr(task, key, value)

    def rename(self, task_id: int, name: str) -> None:
        """Shortcut for ``g.get(task_id).name = name``."""
        self.get(task_id).name = name

    def p2p(
        self,
        src: int,
        dst: int,
        bits: int,
        *,
        path: list[tuple[int, int]] | None = None,
        routing: str = "xy",
        bypass: bool | None = None,
        release_bits: int = 0,
        store_bits: int = 0,
        order: int = 0,
        start_cycle: int = 0,
        deps: Iterable[int] = (),
        name: str = "",
        task_id: int | None = None,
    ) -> int:
        self._check_positive(bits, "bits")
        self._check_card(src)
        self._check_card(dst)
        if src == dst:
            raise ValueError("P2P src and dst must differ")
        self._check_routing(routing)
        if path is not None:
            self._check_path(path, src=src, dst=dst)
        tid = self._reserve_task_id(task_id)
        task = P2P(
            task_id=tid,
            deps=self._check_deps(deps),
            name=name,
            release_bits=release_bits,
            store_bits=store_bits,
            order=order,
            start_cycle=start_cycle,
            src=src,
            dst=dst,
            bits=bits,
            path=path,
            routing=routing,
            bypass=bypass,
        )
        self._add(task)
        return tid

    def multicast(
        self,
        src: int,
        dsts: list[int],
        bits: int,
        *,
        tree: list[tuple[int, int]] | None = None,
        routing: str = "xy",
        bypass: bool | None = None,
        release_bits: int = 0,
        store_bits: int = 0,
        order: int = 0,
        start_cycle: int = 0,
        deps: Iterable[int] = (),
        name: str = "",
        task_id: int | None = None,
    ) -> int:
        self._check_positive(bits, "bits")
        self._check_card(src)
        if not dsts:
            raise ValueError("multicast requires at least one destination")
        for dst in dsts:
            self._check_card(dst)
        if all(dst == src for dst in dsts):
            raise ValueError("multicast destinations must include a card other than src")
        self._check_routing(routing)
        if tree is not None:
            self._check_tree(tree, src=src)
        tid = self._reserve_task_id(task_id)
        task = Multicast(
            task_id=tid,
            deps=self._check_deps(deps),
            name=name,
            release_bits=release_bits,
            store_bits=store_bits,
            order=order,
            start_cycle=start_cycle,
            src=src,
            dsts=list(dsts),
            bits=bits,
            tree=tree,
            routing=routing,
            bypass=bypass,
        )
        self._add(task)
        return tid

    def compute(
        self,
        card: int,
        ops: int,
        *,
        kind: str = "tensor",
        slot: int = 0,
        memory_slot: int | None = None,
        release_memory_slot: int = 0,
        store_memory_slot: int = 0,
        release_bits: int = 0,
        store_bits: int = 0,
        order: int = 0,
        start_cycle: int = 0,
        deps: Iterable[int] = (),
        name: str = "",
        task_id: int | None = None,
    ) -> int:
        self._check_card(card)
        self._check_positive(ops, "ops")
        kind = kind.lower()
        if kind not in {"tensor", "vector"}:
            raise ValueError(f"unsupported compute kind {kind!r}")
        if memory_slot is not None:
            release_memory_slot = memory_slot
            store_memory_slot = memory_slot
        self._check_compute_slot(slot)
        self._check_memory_slot(release_memory_slot, "release_memory_slot")
        self._check_memory_slot(store_memory_slot, "store_memory_slot")
        tid = self._reserve_task_id(task_id)
        task = Compute(
            task_id=tid,
            deps=self._check_deps(deps),
            name=name,
            release_bits=release_bits,
            store_bits=store_bits,
            order=order,
            start_cycle=start_cycle,
            card=card,
            ops=ops,
            kind=kind,
            slot=slot,
            release_memory_slot=release_memory_slot,
            store_memory_slot=store_memory_slot,
        )
        self._add(task)
        return tid

    def wait(
        self,
        card: int | None,
        cycles: int,
        *,
        slot: int = 0,
        link: int | None = None,
        memory_slot: int | None = None,
        release_memory_slot: int = 0,
        store_memory_slot: int = 0,
        release_bits: int = 0,
        store_bits: int = 0,
        order: int = 0,
        start_cycle: int = 0,
        deps: Iterable[int] = (),
        name: str = "",
        task_id: int | None = None,
    ) -> int:
        self._check_positive(cycles, "cycles")
        if (card is None) == (link is None):
            raise ValueError("wait() requires exactly one of `card` or `link`")
        if card is not None:
            self._check_card(card)
            self._check_compute_slot(slot)
        if link is not None:
            self._check_link(link)
            if release_bits or store_bits:
                raise ValueError(
                    "wait() with a link target cannot carry release_bits/store_bits "
                    "(memory tracking needs a card)"
                )
        if memory_slot is not None:
            release_memory_slot = memory_slot
            store_memory_slot = memory_slot
        if card is not None:
            self._check_memory_slot(release_memory_slot, "release_memory_slot")
            self._check_memory_slot(store_memory_slot, "store_memory_slot")
        tid = self._reserve_task_id(task_id)
        task = Wait(
            task_id=tid,
            deps=self._check_deps(deps),
            name=name,
            release_bits=release_bits,
            store_bits=store_bits,
            order=order,
            start_cycle=start_cycle,
            card=card,
            cycles=cycles,
            slot=slot,
            link=link,
            release_memory_slot=release_memory_slot,
            store_memory_slot=store_memory_slot,
        )
        self._add(task)
        return tid

    def to_meshsim(
        self,
        trace_path: str | Path,
        cfg_path: str | Path,
        script_path: str | Path,
        *,
        config: str | Path | None = "input/cfg/mesh2d_2x2.cfg",
        tensor_power_tops: float | None = None,
        vector_power_tops: float | None = None,
        binary: str = "./build/trace_demo",
        output_dir: str | Path | None = None,
        **overrides,
    ) -> Path:
        """Write three files describing a complete MeshSim run.

        ``trace_path``  - the lowered trace file.
        ``cfg_path``    - a cfg derived from ``config`` (the base template) by
                          applying topology-derived overrides plus any
                          explicit ``tensor_power_tops``/``vector_power_tops``.
                          Comments in the base file are dropped.
        ``script_path`` - a one-line shell script that runs ``binary`` against
                          the trace and cfg.

        Power-of-compute resolution (kwarg > base cfg > error) feeds both the
        trace's ops->cycles conversion and the values written into the
        generated cfg, so the two stay in sync.
        """
        from .config import meshsim_config
        from .lower_meshsim import write_trace

        tensor_tops, vector_tops = self._resolve_power_tops(
            config, tensor_power_tops, vector_power_tops
        )

        # Topology-derived cfg overrides; caller-provided **overrides win.
        cfg_overrides: dict[str, object] = {
            "mesh_rows": self.topology.rows,
            "mesh_cols": self.topology.cols,
        }
        if getattr(self.topology, "compute_resources_per_card", 1) != 1:
            cfg_overrides["compute_resources_per_card"] = self.topology.compute_resources_per_card
        if getattr(self.topology, "memory_nodes_per_card", 1) != 1:
            cfg_overrides["memory_nodes_per_card"] = self.topology.memory_nodes_per_card
        if tensor_power_tops is not None:
            cfg_overrides["tensor_power"] = tensor_tops
        if vector_power_tops is not None:
            cfg_overrides["vector_power"] = vector_tops
        cfg_overrides.update(overrides)

        # Trace.
        trace_path = Path(trace_path)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        write_trace(
            self._tasks,
            self.topology,
            trace_path,
            tensor_power_tops=tensor_tops,
            vector_power_tops=vector_tops,
        )

        # Cfg derived from the base template + overrides.
        cfg_path = Path(cfg_path)
        if config is None:
            raise ValueError(
                "to_meshsim() needs a base `config` to derive the run cfg; pass "
                "the path to a baseline cfg or call write_trace() directly."
            )
        meshsim_config(
            base=config,
            directory=cfg_path.parent,
            name=cfg_path.name,
            **cfg_overrides,
        )

        # One-line runner script.
        script_path = Path(script_path)
        script_path.parent.mkdir(parents=True, exist_ok=True)
        command = f'{binary} "{trace_path}" --config "{cfg_path}"'
        if output_dir is not None:
            command += f' output_dir "{output_dir}"'
        script_path.write_text(command + "\n")

        return trace_path

    @staticmethod
    def _resolve_power_tops(
        config: str | Path | None,
        tensor_override: float | None,
        vector_override: float | None,
    ) -> tuple[float, float]:
        tensor_tops = tensor_override
        vector_tops = vector_override

        if config is not None and (tensor_tops is None or vector_tops is None):
            cfg_path = Path(config)
            if not cfg_path.is_file():
                raise FileNotFoundError(f"MeshSim cfg not found: {cfg_path}")
            for raw in cfg_path.read_text().splitlines():
                line = raw.split("#", 1)[0].strip()
                if not line or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip()
                if key == "tensor_power" and tensor_tops is None:
                    tensor_tops = float(value)
                elif key == "vector_power" and vector_tops is None:
                    vector_tops = float(value)

        if tensor_tops is None or vector_tops is None:
            missing = [
                name for name, value in (
                    ("tensor_power_tops", tensor_tops),
                    ("vector_power_tops", vector_tops),
                ) if value is None
            ]
            raise ValueError(
                f"to_meshsim(): no value for {missing}; pass them explicitly or "
                "set config= to a cfg containing tensor_power/vector_power"
            )
        return tensor_tops, vector_tops

    def to_booksim(
        self,
        trace_path: str | Path,
        cfg_path: str | Path,
        script_path: str | Path,
        *,
        config: str | Path | None = "input/cfg/booksim/cmesh_default.cfg",
        flit_width: int | None = None,
        multicast_in_network: bool = True,
        topology: str = "cmesh",
        tensor_power_tops: float | None = None,
        vector_power_tops: float | None = None,
        max_packet_flits: int | None = None,
        binary: str = "./third_party/booksim/src/booksim",
        output_dir: str | Path | None = None,
        output_log: str | Path | None = None,
        **overrides,
    ) -> Path:
        """Write three files describing a complete BookSim run.

        ``trace_path``  - the lowered BookSim trace.
        ``cfg_path``    - a cfg derived from ``config`` (the base template)
                          with topology overrides applied.
        ``script_path`` - a one-line shell script ``<binary> <cfg> <trace> > <log>``.

        Route-mode multicast uses BookSim native multicast by default. Pass
        ``multicast_in_network=False`` to force fan-out unicast packets.

        ``flit_width`` is resolved from the kwarg first, then from the base
        cfg's ``channel_width``. Per-kind power values (used to convert
        ``Compute.ops`` to BookSim WAIT cycles) follow the same kwarg-then-cfg
        resolution that ``to_meshsim`` uses.

        Log path resolution (first non-None wins):
          1. ``output_log`` - explicit log file path.
          2. ``output_dir`` - log goes to ``<output_dir>/<script_stem>.log``.
          3. fallback: next to the script, ``<script_path>.log``.
        """
        from .config import booksim_config
        from .lower_booksim import write_trace

        # Resolve compute power for the Compute->WAIT conversion. The BookSim
        # cfg syntax doesn't carry tensor_power/vector_power, so we only look
        # at the kwargs and fall back to the same defaults to_meshsim uses.
        tensor_tops = 256.0 if tensor_power_tops is None else tensor_power_tops
        vector_tops = 8.0 if vector_power_tops is None else vector_power_tops

        # Resolve flit_width: kwarg > cfg's channel_width > error.
        if flit_width is None:
            flit_width = self._channel_width_from_cfg(config)
        if flit_width is None:
            raise ValueError(
                "to_booksim() needs flit_width; pass it explicitly or supply a "
                "base cfg containing channel_width"
            )

        # Build cfg overrides from the IR's topology + per-run knobs.
        # Caller-provided **overrides win over IR-derived defaults.
        cfg_overrides: dict[str, object] = {
            "topology": topology,
            "channel_width": flit_width,
            "multicast_enabled": 1,
        }
        if topology == "cmesh":
            cfg_overrides.update({
                "n": 2, "c": 4, "xr": 2, "yr": 2,
                "x": self.topology.cols,
                "y": self.topology.rows,
            })
        else:  # plain mesh
            cfg_overrides.update({
                "n": 2,
                "k_sizes": [self.topology.cols, self.topology.rows],
            })
        cfg_overrides.update(overrides)

        if config is None:
            raise ValueError(
                "to_booksim() needs a base `config` to derive the run cfg"
            )

        # Trace.
        trace_path = Path(trace_path)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        write_trace(
            self._tasks,
            self.topology,
            trace_path,
            flit_width=flit_width,
            multicast_in_network=multicast_in_network,
            topology=topology,
            tensor_power_tops=tensor_tops,
            vector_power_tops=vector_tops,
            max_packet_flits=max_packet_flits,
        )

        # Cfg derived from the base template + topology overrides.
        cfg_path = Path(cfg_path)
        booksim_config(
            base=config,
            directory=cfg_path.parent,
            name=cfg_path.name,
            **cfg_overrides,
        )

        # Runner script: <binary> <cfg> <trace> > <log>
        script_path = Path(script_path)
        script_path.parent.mkdir(parents=True, exist_ok=True)
        if output_log is not None:
            log_path = Path(output_log)
        elif output_dir is not None:
            log_path = Path(output_dir) / f"{script_path.stem}.log"
        else:
            log_path = script_path.with_suffix(".log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        script_path.write_text(
            f'{binary} "{cfg_path}" "{trace_path}" > "{log_path}"\n'
        )

        return trace_path

    @staticmethod
    def _channel_width_from_cfg(config: str | Path | None) -> int | None:
        if config is None:
            return None
        cfg_path = Path(config)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"BookSim cfg not found: {cfg_path}")
        for raw in cfg_path.read_text().splitlines():
            line = raw.split("//", 1)[0].strip()
            if not line or "=" not in line:
                continue
            if line.endswith(";"):
                line = line[:-1].strip()
            key, _, value = line.partition("=")
            if key.strip() == "channel_width":
                return int(value.strip())
        return None

    @staticmethod
    def _resolve_filepath(directory: str | Path, name: str) -> Path:
        if not name:
            raise ValueError("name must be non-empty")
        name_path = Path(name)
        if name_path.is_absolute():
            raise ValueError(f"name must not be an absolute path: {name!r}")
        return Path(directory) / name_path

    def _reserve_task_id(self, task_id: int | None) -> int:
        if task_id is None:
            task_id = self._next_id
        if task_id < 0:
            raise ValueError(f"task_id must be non-negative, got {task_id}")
        if task_id in self._by_id:
            raise ValueError(f"duplicate task_id {task_id}")
        self._next_id = max(self._next_id, task_id + 1)
        return task_id

    def _add(self, task: TaskLike) -> None:
        self._tasks.append(task)
        self._by_id[task.task_id] = task

    def _check_deps(self, deps: Iterable[int]) -> set[int]:
        dep_set = set(deps)
        missing = sorted(dep for dep in dep_set if dep not in self._by_id)
        if missing:
            raise ValueError(f"unknown dependency task_id(s): {missing}")
        return dep_set

    def _check_card(self, card: int) -> None:
        if hasattr(self.topology, "is_valid_idx") and not self.topology.is_valid_idx(card):
            raise ValueError(f"invalid card id {card}")

    def _check_compute_slot(self, slot: int) -> None:
        per_card = getattr(self.topology, "compute_resources_per_card", None)
        if per_card is None:
            return
        if not 0 <= slot < per_card:
            raise ValueError(
                f"compute slot {slot} out of range "
                f"[0, {per_card}) for this topology"
            )

    def _check_memory_slot(self, slot: int, label: str) -> None:
        per_card = getattr(self.topology, "memory_nodes_per_card", None)
        if per_card is None:
            return
        if not 0 <= slot < per_card:
            raise ValueError(
                f"{label} {slot} out of range [0, {per_card}) for this topology"
            )

    def _check_link(self, link: int) -> None:
        info = None
        if hasattr(self.topology, "get_link_info"):
            try:
                info = self.topology.get_link_info(link)
            except Exception:
                info = None
        if info is None:
            raise ValueError(f"invalid link id {link} for this topology")

    def _check_path(
        self,
        path: list[tuple[int, int]],
        *,
        src: int,
        dst: int,
    ) -> None:
        if not path:
            raise ValueError("explicit P2P path cannot be empty")
        if path[0][0] != src or path[-1][1] != dst:
            raise ValueError("explicit P2P path endpoints do not match src/dst")
        for idx, edge in enumerate(path):
            self._check_edge(edge)
            if idx and path[idx - 1][1] != edge[0]:
                raise ValueError("explicit P2P path is not contiguous")

    def _check_tree(self, tree: list[tuple[int, int]], *, src: int) -> None:
        if not tree:
            raise ValueError("explicit multicast tree cannot be empty")
        for edge in tree:
            self._check_edge(edge)
        if all(edge_src != src for edge_src, _ in tree):
            raise ValueError("explicit multicast tree has no root edge")

    def _check_edge(self, edge: tuple[int, int]) -> None:
        edge_src, edge_dst = edge
        self._check_card(edge_src)
        self._check_card(edge_dst)
        if not self.topology.are_neighbors(edge_src, edge_dst):
            raise ValueError(f"edge {edge} is not adjacent in the mesh")

    @staticmethod
    def _check_positive(value: int, label: str) -> None:
        if value <= 0:
            raise ValueError(f"{label} must be positive, got {value}")

    @staticmethod
    def _check_routing(routing: str) -> None:
        if routing.lower() != "xy":
            raise ValueError(f"unsupported routing {routing!r}")
