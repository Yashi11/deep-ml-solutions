import numpy as np

class VirtualKVCacheManager:
    def __init__(self, num_physical_blocks: int, block_size: int, hidden_dim: int):
        """
        Initialize the virtual memory KV cache manager.

        Args:
            num_physical_blocks: Total number of physical memory blocks
            block_size: Number of token slots per block
            hidden_dim: Dimension of each key/value vector
        """
        # Physical block -> owning sequence map (None means free)
        self.page_table = [None]*num_physical_blocks
        self.sequence_blocks = {}
        self.block_size = block_size
        self.kv_cache = np.zeros((num_physical_blocks,block_size, 2, hidden_dim))
        self.written = np.zeros((num_physical_blocks,block_size),dtype=bool)


    def allocate_block(self, seq_id: int) -> int:
        """Allocate a new physical block for seq_id. Return logical index or -1."""
        for idx, owner in enumerate(self.page_table):
            if owner==None:
                self.page_table[idx]=seq_id
                self.written[idx]=False
                blocks = self.sequence_blocks.setdefault(seq_id,[])
                blocks.append(idx)
                return len(blocks)-1
        return -1

    def write(self, seq_id: int, position: int, key: np.ndarray, value: np.ndarray) -> bool:
        """Write KV pair at token position. Auto-allocates blocks. Return success."""
        if position < 0:
            return False
        key = np.asarray(key)
        value = np.asarray(value)
        expected_shape = (self.kv_cache.shape[-1],)

        if key.shape != expected_shape or value.shape != expected_shape:
            return False

        logical_idx, token_idx = divmod(position, self.block_size)

        blocks = self.sequence_blocks.get(seq_id, [])
        additional_blocks = max(0, logical_idx + 1 - len(blocks))

        # Check first so a failed write doesn't allocate partial capacity.
        if additional_blocks > self.get_num_free_blocks():
            return False

        for _ in range(additional_blocks):
            self.allocate_block(seq_id)

        physical_idx = self.sequence_blocks[seq_id][logical_idx]

        self.kv_cache[physical_idx, token_idx, 0] = key
        self.kv_cache[physical_idx, token_idx, 1] = value
        self.written[physical_idx, token_idx] = True

        return True

    def read(self, seq_id: int, position: int):
        """Read KV pair at token position. Return (key, value) or (None, None)."""
        if position < 0:
            return None, None

        logical_idx, token_idx = divmod(position, self.block_size)
        blocks = self.sequence_blocks.get(seq_id, [])

        if logical_idx >= len(blocks):
            return None, None

        physical_idx = blocks[logical_idx]

        if not self.written[physical_idx, token_idx]:
            return None, None

        key = self.kv_cache[physical_idx, token_idx, 0].copy()
        value = self.kv_cache[physical_idx, token_idx, 1].copy()

        return key, value

    def free_sequence(self, seq_id: int) -> int:
        """Free all blocks for seq_id. Return number of blocks freed."""
        blocks = self.sequence_blocks.pop(seq_id, [])

        for physical_idx in blocks:
            self.page_table[physical_idx] = None
            self.written[physical_idx] = False
            self.kv_cache[physical_idx] = 0

        return len(blocks)

    def get_num_free_blocks(self) -> int:
        """Return number of unallocated physical blocks."""
        return sum(owner is None for owner in self.page_table)

    def get_page_table(self, seq_id: int) -> list:
        """Return list of physical block indices in logical order for seq_id."""
        return self.sequence_blocks.get(seq_id, []).copy()
