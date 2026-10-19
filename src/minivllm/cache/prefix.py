from __future__ import annotations

from collections.abc import Sequence

from minivllm.cache.pool import BlockPool


class _Node:
    __slots__ = ("block", "children", "parent", "tokens")

    def __init__(self, tokens: tuple[int, ...], parent: _Node | None) -> None:
        self.tokens = tokens
        self.parent = parent
        self.children: dict[tuple[int, ...], _Node] = {}
        self.block: int | None = None


class PrefixCache:
    def __init__(self, pool: BlockPool, block_size: int, namespace: str, max_nodes: int) -> None:
        self._pool = pool
        self._block_size = block_size
        self._namespace = namespace
        self._max_nodes = max_nodes
        self._roots: dict[tuple[str, str], _Node] = {}
        self._by_block: dict[int, _Node] = {}
        self._node_count = 0
        pool.set_eviction_listener(self._evict)

    @property
    def node_count(self) -> int:
        return self._node_count

    def acquire(self, scope: str, prompt_ids: Sequence[int]) -> list[int]:
        node = self._roots.get((self._namespace, scope))
        blocks: list[int] = []
        size = self._block_size
        for start in range(0, (len(prompt_ids) - 1) // size * size, size):
            if node is None:
                break
            node = node.children.get(tuple(prompt_ids[start : start + size]))
            if node is None or node.block is None:
                break
            blocks.append(node.block)
        self._pool.acquire(blocks)
        return blocks

    def publish(self, scope: str, prompt_ids: Sequence[int], block_ids: Sequence[int]) -> int:
        size = self._block_size
        full_blocks = len(prompt_ids) // size
        if full_blocks == 0:
            return 0
        key = (self._namespace, scope)
        root = self._roots.get(key) or _Node((), None)
        node = root
        published = 0
        for index in range(full_blocks):
            tokens = tuple(prompt_ids[index * size : (index + 1) * size])
            child = node.children.get(tokens)
            if child is None:
                if self._node_count >= self._max_nodes:
                    break
                child = _Node(tokens, node)
                node.children[tokens] = child
                self._node_count += 1
            if child.block is None:
                block = block_ids[index]
                self._pool.mark_cached(block)
                child.block = block
                self._by_block[block] = child
                published += 1
            node = child
        if root.children:
            self._roots[key] = root
        return published

    def check(self) -> None:
        seen = 0
        for root in self._roots.values():
            stack = list(root.children.values())
            while stack:
                node = stack.pop()
                seen += 1
                if node.block is None:
                    assert node.children
                else:
                    assert self._by_block[node.block] is node
                stack.extend(node.children.values())
        assert seen == self._node_count <= self._max_nodes

    def _evict(self, block: int) -> None:
        node: _Node | None = self._by_block.pop(block)
        assert node is not None
        node.block = None
        while node is not None and node.parent is not None and node.block is None and not node.children:
            parent = node.parent
            del parent.children[node.tokens]
            self._node_count -= 1
            node = parent
        if node is not None and node.parent is None and not node.children:
            self._roots = {key: root for key, root in self._roots.items() if root is not node}
