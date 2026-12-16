"""Pluckable layout: sentences, tree/graph. stdlib only."""
from __future__ import annotations

from .reading import block_in_rects, classify_layout, order_blocks
from .sentences import _sentences, split_sentences
from .tree import SectionNode, build_tree, find_node_by_id, find_node_for_span, iter_nodes
from .types import SECTION_DEFAULTS, FieldAnchors
__all__ = ["FieldAnchors", "SECTION_DEFAULTS", "SectionNode", "_sentences",
           "block_in_rects", "build_tree", "classify_layout",
           "find_node_by_id", "find_node_for_span",
           "iter_nodes", "order_blocks", "split_sentences"]
