from __future__ import annotations

import asyncio
import contextlib
import logging
from contextlib import AbstractContextManager
from typing import Any

from brain_engine.config import Settings
from brain_engine.graph import GraphBackend, GraphFact, GraphitiBackend
from brain_engine.leftovers import LeftoverServersError
from brain_engine.metrics import Metrics, Timing
from brain_engine.store import MemoryStore, SearchResult

logger = logging.getLogger(__name__)

# A memory removed by mistake comes back only through a new ingest, about 20 s of OpenAI calls. This
# caps what a wrong Markdown folder can cost a sync that nobody told to remove more.
MAX_UNCONFIRMED_REMOVALS = 20


class MemoryService:
    def __init__(self, store: MemoryStore, graph: GraphBackend, metrics: Metrics | None = None) -> None:
        self.store = store
        self.graph = graph
        self.metrics = metrics or Metrics(store.state_dir)
        # Set up by start(ingest_in_background=True): memory ids waiting for the graph, in write order.
        self._ingest_queue: asyncio.Queue[str] | None = None
        self._queued: set[str] = set()
        self._ingest_worker: asyncio.Task[None] | None = None

    def _measure(self, op: str, chars: int | None = None) -> AbstractContextManager[Timing]:
        # Every public operation is timed; graph awaits run inside `timing.graph()`.
        return self.metrics.measure(op, memories=self.store.count, chars=chars)

    @classmethod
    def from_settings(cls, settings: Settings) -> "MemoryService":
        store = MemoryStore(
            settings.memory_dir,
            actor=settings.actor,
            human_id=settings.human_id,
            state_dir=settings.state_dir,
            kinds=settings.kinds,
            dated_kinds=settings.dated_kinds,
        )
        graph = GraphitiBackend(
            settings.state_dir,
            enabled=settings.graph_enabled,
            name=settings.name,
            model=settings.graph_model,
            small_model=settings.graph_small_model,
            llm_base_url=settings.graph_base_url,
            llm_api_key_env=settings.graph_api_key_env,
            embedding=settings.embedding,
        )
        return cls(store, graph)

    async def start(self, *, ingest_in_background: bool = False) -> None:
        """Open the index and the graph. A long-running server passes `ingest_in_background`, so
        writes return once Markdown and FTS have them and Graphiti ingests them afterwards."""
        self.store.ensure_index()
        try:
            await self.graph.start()
        except LeftoverServersError:
            # Not a reason to serve without the graph: someone has to decide which server's
            # unsaved writes to keep, or wait for one that is still saving.
            raise
        except Exception as exc:
            # Same fallback as per-request graph failures: Markdown + FTS keep working.
            logger.warning("Graphiti unavailable, serving Markdown/FTS only: %s", exc)
            return
        if not ingest_in_background or not self.graph.enabled:
            return
        self._ingest_queue = asyncio.Queue()
        self._ingest_worker = asyncio.create_task(self._ingest_queued())
        # A graph that reopens on a new redis-server lacks what its old one had not saved, and
        # ingests that failed while it was gone.
        self.graph.on_reopen = self._catch_up
        self._catch_up()

    def _catch_up(self) -> None:
        # Catch up on what the graph missed: memories pulled from git, or still queued at the last
        # stop. These are the memories sync_graph would ingest.
        for memory_id in self._not_in_graph():
            self._queue_ingest(memory_id)

    def _not_in_graph(self, searchable: list[tuple[str, str, str]] | None = None) -> list[str]:
        """The searchable, current memories whose text the graph doesn't have, in path order.

        Read from the index and graph-state, without parsing the vault. Ingest checks again from
        the file, so a memory edited since the index last looked is still ingested once.
        """
        ingested = self.graph.ingested_hashes()
        return [
            memory_id
            for memory_id, content_hash, status in (self.store.searchable_hashes() if searchable is None else searchable)
            if status != "superseded" and ingested.get(memory_id) != content_hash
        ]

    async def close(self) -> None:
        self.graph.on_reopen = None
        if self._ingest_worker is not None:
            # Don't wait for an ingest in flight: the next start queues it again.
            self._ingest_worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._ingest_worker
            self._ingest_worker = self._ingest_queue = None
            self._queued.clear()
        await self.graph.close()

    async def graph_idle(self) -> None:
        """Wait until the graph has ingested every queued memory."""
        if self._ingest_queue is not None:
            await self._ingest_queue.join()

    def _queue_ingest(self, memory_id: str) -> None:
        assert self._ingest_queue is not None
        # A memory edited again before its turn is ingested once, with its newest text.
        if memory_id not in self._queued:
            self._queued.add(memory_id)
            self._ingest_queue.put_nowait(memory_id)

    async def _ingest_queued(self) -> None:
        assert self._ingest_queue is not None
        # One ingest at a time: Graphiti resolves each episode's entities against the graph so far.
        while True:
            memory_id = await self._ingest_queue.get()
            self._queued.discard(memory_id)
            try:
                await self._ingest_in_background(memory_id)
            except Exception as exc:
                # The worker must outlive any one memory. The next start queues this one again.
                logger.warning("Graphiti could not ingest %s: %s", memory_id, exc)
            finally:
                self._ingest_queue.task_done()

    async def _ingest_in_background(self, memory_id: str) -> None:
        try:
            record = self.store.record(memory_id)
        except KeyError:
            return  # removed from the vault since it was queued
        with self._measure("graph_ingest", len(record.content)) as timing:
            try:
                with timing.graph():
                    result = await self.graph.ingest(record)
            except asyncio.CancelledError:
                timing.discard = True  # cut off by a stop, not a timing worth keeping
                raise
            timing.discard = bool(result.get("skipped"))

    async def _index(self, memory_id: str, timing: Timing) -> dict[str, Any]:
        """Hand a written memory to the graph: queued while the service runs, otherwise right away."""
        if self._ingest_queue is not None:
            self._queue_ingest(memory_id)
            return {"queued": True, "memory_id": memory_id}
        try:
            record = self.store.record(memory_id)
            with timing.graph():
                return await self.graph.ingest(record)
        except Exception as exc:
            return {"indexed": False, "error": str(exc)}

    async def search(
        self,
        query: str,
        limit: int = 5,
        kind: str | None = None,
        include_history: bool = False,
    ) -> dict[str, Any]:
        with self._measure("search_memory") as timing:
            # Keep each retrieval source compact. Agents can fetch full Markdown with get_memory.
            document_results: list[SearchResult] = self.store.search(
                query=query,
                limit=limit,
                kind=kind,
                include_superseded=include_history,
            )
            graph_error = None
            try:
                with timing.graph():
                    raw_graph_results: list[GraphFact] = await self.graph.search(
                        query=query,
                        limit=limit * 2,
                        include_invalidated=include_history,
                    )
                if self.graph.enabled:
                    timing.keyword_only = bool(getattr(raw_graph_results, "keyword_only", False))
                graph_results = []
                seen_facts: set[str] = set()
                for fact in raw_graph_results:
                    normalized = " ".join(fact.fact.casefold().split())
                    if normalized in seen_facts:
                        continue
                    seen_facts.add(normalized)

                    if not include_history and self._has_no_current_source(fact.source_memory_ids):
                        continue

                    graph_results.append(fact)
                    if len(graph_results) >= limit:
                        break
            except Exception as exc:
                graph_results = []
                graph_error = str(exc)
                timing.error = graph_error

            return {
                "facts": [fact.__dict__ for fact in graph_results],
                "memories": [result.__dict__ for result in document_results],
                "graph_error": graph_error,
            }

    def _has_no_current_source(self, memory_ids: list[str]) -> bool:
        # store.search() has just brought the index up to date, so its statuses are current.
        return _no_current_source(memory_ids, self.store.statuses(memory_ids))

    async def graph_snapshot(self) -> dict[str, Any]:
        """Entities and facts for the /graph viewer, with `current` decided the same way as search."""
        with self._measure("graph_view") as timing:
            try:
                with timing.graph():
                    snapshot = await self.graph.snapshot()
            except Exception as exc:
                return {"enabled": True, "nodes": [], "edges": [], "memories": {}, "error": str(exc)}
            # Read the vault once: the viewer needs the title and status of every fact's sources.
            records = {record.id: record for record in self.store.iter_records(searchable_only=False)}
            statuses = {memory_id: str(record.metadata.get("status", "draft")) for memory_id, record in records.items()}
            memories: dict[str, dict[str, Any]] = {}
            for edge in snapshot["edges"]:
                for memory_id in edge["source_memory_ids"]:
                    record = records.get(memory_id)
                    if record is None or memory_id in memories:
                        continue
                    memories[memory_id] = {
                        "title": record.metadata.get("title"),
                        "type": record.metadata.get("type"),
                        "path": record.path,
                        "status": statuses[memory_id],
                        "verified_by_user": bool(record.metadata.get("verified_by_user", False)),
                    }
                edge["current"] = edge["invalid_at"] is None and not _no_current_source(edge["source_memory_ids"], statuses)
            return {**snapshot, "memories": memories, "error": None}

    def get(self, memory_id: str, offset: int = 0, max_chars: int = 8000) -> dict[str, Any]:
        with self._measure("get_memory"):
            return self.store.get(memory_id, offset, max_chars)

    async def remember(self, **kwargs: Any) -> dict[str, Any]:
        with self._measure("remember", len(kwargs["content"])) as timing:
            result = self.store.remember(**kwargs)
            if result.get("duplicate"):
                return {**result, "graph": {"skipped": True, "reason": "exact duplicate"}}
            return {**result, "graph": await self._index(result["id"], timing)}

    async def remember_session(self, **kwargs: Any) -> dict[str, Any]:
        with self._measure("remember_session", len(kwargs["summary"])) as timing:
            result = self.store.remember_session(**kwargs)
            summary = result["summary"]
            if not summary.get("duplicate"):
                result["graph"] = await self._index(summary["id"], timing)
            else:
                result["graph"] = {"skipped": True, "reason": "exact duplicate"}
            return result

    async def edit(self, memory_id: str, content: str, reason: str | None = None) -> dict[str, Any]:
        with self._measure("edit_memory", len(content)) as timing:
            result = self.store.edit(memory_id, content, reason)
            return {**result, "graph": await self._index(memory_id, timing)}

    async def correct(
        self,
        memory_id: str,
        correction: str,
        reason: str,
        source: str | None = None,
    ) -> dict[str, Any]:
        with self._measure("correct_memory", len(correction)) as timing:
            result = self.store.correct(memory_id, correction, reason, source)
            if not result.get("corrected"):
                return {**result, "graph": {"skipped": True}}
            # Do not delete the old episode. The correction is a new episode so Graphiti can preserve
            # history and invalidate contradictory old facts rather than erasing the past.
            return {**result, "graph": await self._index(result["id"], timing)}

    def verify(self, memory_id: str) -> dict[str, Any]:
        with self._measure("verify_memory"):
            return self.store.verify(memory_id)

    def _memories_to_remove(self, allow_mass_removal: bool) -> tuple[list[str], str | None]:
        """The memories whose Markdown file is gone, or why a sync should keep them for now."""
        if not self.graph.enabled:
            return [], None
        on_disk = self.store.ids()
        gone = sorted(self.graph.memory_ids() - on_disk)
        if not gone:
            return [], None
        unparsed = self.store.unparsed_paths()
        if unparsed:
            # A broken file has no id, so it may hold any of them. Once fixed, it needs no new ingest.
            return [], f"not removed: these files don't parse and may hold the memories that look deleted: {', '.join(unparsed)}"
        if not allow_mass_removal:
            if not on_disk:
                return [], f"not removed: {self.store.root} holds no memories"
            if len(gone) > MAX_UNCONFIRMED_REMOVALS:
                return [], (
                    f"not removed: {len(gone)} memories look deleted, more than the "
                    f"{MAX_UNCONFIRMED_REMOVALS} a sync removes unasked. If they are, run sync-graph --allow-mass-removal"
                )
        return gone, None

    async def sync_graph(self, *, allow_mass_removal: bool = False) -> dict[str, Any]:
        with self._measure("sync_memory_graph") as timing:
            indexed = 0
            removed = 0
            skipped = 0
            errors: list[dict[str, str]] = []
            # Markdown is authoritative: a memory whose file is gone takes its episode with it.
            # Removals go first, so the ingests below don't resolve entities against their facts.
            gone, held_back = self._memories_to_remove(allow_mass_removal)
            if held_back:
                errors.append({"error": held_back})
            for memory_id in gone:
                try:
                    with timing.graph():
                        if await self.graph.remove(memory_id):
                            removed += 1
                except Exception as exc:
                    errors.append({"memory_id": memory_id, "error": str(exc)})
            # Superseded memories keep the historical episodes already in the graph, but a source
            # already marked superseded before Graphiti was enabled is not newly ingested.
            searchable = self.store.searchable_hashes()
            missing = self._not_in_graph(searchable)
            skipped += len(searchable) - len(missing)
            for memory_id in missing:
                try:
                    record = self.store.record(memory_id)
                except KeyError:
                    continue  # deleted since the index listed it
                try:
                    with timing.graph():
                        result = await self.graph.ingest(record)
                    if result.get("skipped"):
                        skipped += 1
                    elif result.get("indexed"):
                        indexed += 1
                except Exception as exc:
                    errors.append({"memory_id": record.id, "error": str(exc)})
            if errors:
                timing.error = held_back or f"{len(errors)} memories failed to sync"
            return {"indexed": indexed, "removed": removed, "skipped": skipped, "errors": errors}


def _no_current_source(memory_ids: list[str], statuses: dict[str, str]) -> bool:
    # A local guardrail around Graphiti invalidation: a fact whose every source is superseded in
    # Markdown, or deleted and waiting for the next sync to remove its episode, is not current.
    return bool(memory_ids) and all(statuses.get(memory_id) in (None, "superseded") for memory_id in memory_ids)
