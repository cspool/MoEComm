"""TS/TID/OR token tracker and readiness gates."""


class TileStatus(object):
    def __init__(self, gpu_id, expert_id, row, tile_tokens, token_bytes):
        self.gpu_id = int(gpu_id)
        self.expert_id = int(expert_id)
        self.row = int(row)
        self.tile_tokens = int(tile_tokens)
        self.token_bytes = int(token_bytes)
        self.token_ids = []
        self.dacc = 0
        self.gemm1_ready = False
        self.gemm1_complete = False
        self.gemm2_ready = False
        self.gemm2_complete = False
        self.tbcnt1 = 0
        self.tbcnt2 = 0
        self.arrival_time_us = 0.0
        self.output_time_us = 0.0

    @property
    def key(self):
        return (self.gpu_id, self.expert_id, self.row)

    def register(self, token_id, arrival_time_us):
        if int(token_id) in self.token_ids:
            raise ValueError("duplicate token arrival in one expert tile")
        self.token_ids.append(int(token_id))
        self.dacc += self.token_bytes
        self.arrival_time_us = max(self.arrival_time_us, float(arrival_time_us))
        if len(self.token_ids) == self.tile_tokens:
            self.gemm1_ready = True
        elif len(self.token_ids) > self.tile_tokens:
            raise ValueError("tile received more tokens than its capacity")

    def seal_partial(self):
        if self.token_ids:
            self.gemm1_ready = True


class TokenTracker(object):
    """Functional model of the paper's TS, TID, and OR tables."""

    def __init__(self, topk, tile_tokens=128, ts_entries=1024,
                 or_entries=1024, token_bytes=16):
        self.topk = int(topk)
        self.tile_tokens = int(tile_tokens)
        self.ts_entries = int(ts_entries)
        self.or_entries = int(or_entries)
        self.token_bytes = int(token_bytes)
        self.tiles = {}
        self.next_row = {}
        self.or_table = {}
        self.or_offloads = 0
        self.ts_offloads = 0
        if self.topk <= 0:
            raise ValueError("topk must be positive")

    def _active_tile(self, gpu_id, expert_id):
        expert_key = (int(gpu_id), int(expert_id))
        row = self.next_row.get(expert_key, 0)
        key = expert_key + (row,)
        tile = self.tiles.get(key)
        if tile is None or len(tile.token_ids) >= self.tile_tokens:
            if tile is not None:
                row += 1
                self.next_row[expert_key] = row
                key = expert_key + (row,)
            else:
                self.next_row.setdefault(expert_key, row)
            tile = TileStatus(
                gpu_id, expert_id, row, self.tile_tokens, self.token_bytes
            )
            self.tiles[key] = tile
            if len(self.tiles) > self.ts_entries:
                self.ts_offloads += 1
        return tile

    def register_dispatch(self, gpu_id, expert_id, token_id,
                          arrival_time_us=0.0):
        tile = self._active_tile(gpu_id, expert_id)
        tile.register(token_id, arrival_time_us)
        return tile

    def seal_dispatch(self):
        for tile in self.tiles.values():
            tile.seal_partial()

    def gemm1_ready_tiles(self):
        return sorted(
            (tile for tile in self.tiles.values()
             if tile.gemm1_ready and not tile.gemm1_complete),
            key=lambda item: item.key,
        )

    def complete_gemm1(self, key, tb_count=1):
        tile = self.tiles[key]
        if not tile.gemm1_ready:
            raise RuntimeError("GEMM-1 issued before dispatch readiness")
        tile.tbcnt1 += int(tb_count)
        tile.gemm1_complete = True
        tile.gemm2_ready = True

    def gemm2_ready_tiles(self):
        return sorted(
            (tile for tile in self.tiles.values()
             if tile.gemm2_ready and not tile.gemm2_complete),
            key=lambda item: item.key,
        )

    def complete_gemm2(self, key, completion_time_us=0.0, tb_count=1):
        tile = self.tiles[key]
        if not tile.gemm2_ready:
            raise RuntimeError("GEMM-2 issued before GEMM-1 readiness")
        tile.tbcnt2 += int(tb_count)
        tile.gemm2_complete = True
        tile.output_time_us = float(completion_time_us)
        return list(tile.token_ids)

    def notify_output(self, token_id, completion_time_us=0.0):
        token_id = int(token_id)
        if token_id not in self.or_table and len(self.or_table) >= self.or_entries:
            self.or_offloads += 1
        entry = self.or_table.setdefault(
            token_id, {"nReady": 0, "ready_time_us": 0.0}
        )
        entry["nReady"] += 1
        entry["ready_time_us"] = max(
            entry["ready_time_us"], float(completion_time_us)
        )
        if entry["nReady"] > self.topk:
            raise ValueError("OR entry received more than topk notifications")

    def combine_ready(self, token_id):
        entry = self.or_table.get(int(token_id))
        return bool(entry and entry["nReady"] == self.topk)

    def combine_ready_time(self, token_id):
        if not self.combine_ready(token_id):
            raise RuntimeError("Combine queried before all expert outputs arrived")
        return self.or_table[int(token_id)]["ready_time_us"]

    def stats(self):
        return {
            "ts_entries": len(self.tiles),
            "or_entries": len(self.or_table),
            "tid_tokens": sum(len(tile.token_ids) for tile in self.tiles.values()),
            "ts_offloads": self.ts_offloads,
            "or_offloads": self.or_offloads,
            "gemm1_ready_tiles": sum(
                int(tile.gemm1_ready) for tile in self.tiles.values()
            ),
            "gemm2_complete_tiles": sum(
                int(tile.gemm2_complete) for tile in self.tiles.values()
            ),
            "combine_ready_tokens": sum(
                int(entry["nReady"] == self.topk)
                for entry in self.or_table.values()
            ),
        }
