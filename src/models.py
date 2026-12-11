"""Model variants, selected by name (`--model`).

All models share RelBench's column encoder, relative-time encoder and MLP head
(relbench examples/model.py). Only the message passing differs:
  c1_graphsage  SAGEConv (sum) per edge type, summed over edge types (relbench HeteroGraphSAGE)
  c2_routes     atomic routes (RelGNN), SAGEConv (sum) in place of RelGNN's attention
  c3_attention  TransformerConv per edge type (RelGNN's attention layer), summed over edge types
Every layer: messages summed per node type, then LayerNorm, ReLU, dropout.
New cells are added to MODELS; attention cells also to ATTENTION_MODELS.
"""
from collections import defaultdict
from typing import List, Optional

import torch
from torch import Tensor
from torch_geometric.data import HeteroData
from torch_geometric.nn import MLP, HeteroConv, LayerNorm, SAGEConv, TransformerConv
from torch_geometric.typing import EdgeType, NodeType

from relbench.modeling.nn import HeteroEncoder, HeteroTemporalEncoder

SAGE_AGGR = "sum"        # part of the model definition (brief Section 4.1)
HEAD_NORM = "batch_norm"  # RelBench example


def sage(channels: int) -> torch.nn.Module:
    return SAGEConv((channels, channels), channels, aggr=SAGE_AGGR)


class AttentionConv(torch.nn.Module):
    """TransformerConv with `heads` heads of full width, concatenated and projected back to
    `channels` (RelGNN examples/relgnn_conv.py, 'dim-dim')."""

    def __init__(self, channels: int, heads: int):
        super().__init__()
        self.conv = TransformerConv((channels, channels), channels, heads=heads)
        self.proj = torch.nn.Linear(heads * channels, channels)

    def reset_parameters(self):
        self.conv.reset_parameters()
        self.proj.reset_parameters()

    def forward(self, x, edge_index):
        return self.proj(self.conv(x, edge_index))


def atomic_routes(edge_types: List[EdgeType]) -> list:
    """Atomic routes from the edge types; same logic as RelGNN examples/atomic_routes.py.

    Foreign-key edges are (child, 'f2p_<col>', parent), grouped by child table:
      1 foreign key    -> ('dim-dim', child, rel, parent) and ('dim-dim', parent, 'rev_'+rel, child)
      >=2 foreign keys -> for every ordered pair of different keys (q, v):
                          ('dim-fact-dim', child, rel_q, parent_q, parent_v, 'rev_'+rel_v, child),
                          i.e. parent_v -> child (bridge) -> parent_q in one layer.
    A key to its own table is its own single-key group.
    """
    groups = defaultdict(list)
    for src, rel, dst in edge_types:
        if rel.startswith("f2p"):
            groups[src + "--" + rel if src == dst else src].append((src, rel, dst))
    routes = []
    for edges in groups.values():
        if len(edges) == 1:
            src, rel, dst = edges[0]
            routes += [("dim-dim", src, rel, dst), ("dim-dim", dst, "rev_" + rel, src)]
        else:
            for src, rel_q, dst_q in edges:
                for _, rel_v, dst_v in edges:
                    if rel_q != rel_v:
                        routes.append(("dim-fact-dim", src, rel_q, dst_q, dst_v, "rev_" + rel_v, src))
    return routes


class RouteConv(torch.nn.Module):
    """One atomic route (RelGNN examples/relgnn_conv.py with `conv` in place of attention).

    dim-dim:      src -> dst with `conv`.
    dim-fact-dim: fuse the other endpoint into each bridge row (SAGEConv sum; one such neighbour
                  per row), send the fused rows to dst with `conv`; the fused embedding is also
                  the bridge table's own update.
    """

    def __init__(self, route: tuple, conv: torch.nn.Module, channels: int):
        super().__init__()
        self.route = route
        self.conv = conv
        self.fuse = sage(channels) if route[0] == "dim-fact-dim" else None

    def reset_parameters(self):
        self.conv.reset_parameters()
        if self.fuse is not None:
            self.fuse.reset_parameters()

    def forward(self, x_dict, edge_index_dict):
        if self.fuse is None:
            src, rel, dst = self.route[1:]
            return [(dst, self.conv((x_dict[src], x_dict[dst]), edge_index_dict[(src, rel, dst)]))]
        to_dst, to_bridge = self.route[1:4], self.route[4:]
        bridge, _, dst = to_dst
        fused = self.fuse((x_dict[to_bridge[0]], x_dict[bridge]), edge_index_dict[to_bridge])
        return [(dst, self.conv((fused, x_dict[dst]), edge_index_dict[to_dst])), (bridge, fused)]


class RouteLayer(torch.nn.Module):
    """All routes of one layer, messages summed per node type (RelGNN relgnn_hetero_conv.py).
    `simplified_MP` is not used."""

    def __init__(self, routes: list, make_conv, channels: int):
        super().__init__()
        self.convs = torch.nn.ModuleList(RouteConv(r, make_conv(), channels) for r in routes)

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, x_dict, edge_index_dict):
        out = defaultdict(list)
        for conv in self.convs:
            for node_type, msg in conv(x_dict, edge_index_dict):
                out[node_type].append(msg)
        return {k: torch.stack(v).sum(0) for k, v in out.items()}


class HeteroGNN(torch.nn.Module):
    """Layers of message passing, each followed by LayerNorm, ReLU and dropout per node type
    (structure of relbench HeteroGraphSAGE, plus dropout)."""

    def __init__(self, node_types: List[NodeType], layers: List[torch.nn.Module],
                 channels: int, dropout: float):
        super().__init__()
        self.layers = torch.nn.ModuleList(layers)
        self.norms = torch.nn.ModuleList(
            torch.nn.ModuleDict({nt: LayerNorm(channels, mode="node") for nt in node_types})
            for _ in layers
        )
        self.dropout = torch.nn.Dropout(dropout)

    def reset_parameters(self):
        for layer in self.layers:
            layer.reset_parameters()
        for norm_dict in self.norms:
            for norm in norm_dict.values():
                norm.reset_parameters()

    def forward(self, x_dict, edge_index_dict):
        for layer, norm_dict in zip(self.layers, self.norms):
            x_dict = layer(x_dict, edge_index_dict)
            x_dict = {k: self.dropout(norm_dict[k](x).relu()) for k, x in x_dict.items()}
        return x_dict


def build_layer(model: str, data: HeteroData, channels: int, heads: Optional[int]):
    if model == "c1_graphsage":
        return HeteroConv({et: sage(channels) for et in data.edge_types}, aggr="sum")
    if model == "c2_routes":
        return RouteLayer(atomic_routes(data.edge_types), lambda: sage(channels), channels)
    if model == "c3_attention":
        return HeteroConv({et: AttentionConv(channels, heads) for et in data.edge_types}, aggr="sum")
    raise ValueError(model)


MODELS = ["c1_graphsage", "c2_routes", "c3_attention"]
ATTENTION_MODELS = {"c3_attention"}


class RDLModel(torch.nn.Module):
    def __init__(self, model: str, data: HeteroData, col_stats_dict, channels: int,
                 num_layers: int, dropout: float, heads: Optional[int] = None):
        super().__init__()
        assert (model in ATTENTION_MODELS) == (heads is not None), "heads only for attention models"
        self.encoder = HeteroEncoder(
            channels=channels,
            node_to_col_names_dict={nt: data[nt].tf.col_names_dict for nt in data.node_types},
            node_to_col_stats=col_stats_dict,
        )
        self.temporal_encoder = HeteroTemporalEncoder(
            node_types=[nt for nt in data.node_types if "time" in data[nt]], channels=channels,
        )
        self.gnn = HeteroGNN(
            data.node_types,
            [build_layer(model, data, channels, heads) for _ in range(num_layers)],
            channels, dropout,
        )
        self.head = MLP(channels, out_channels=1, norm=HEAD_NORM, num_layers=1)
        self.encoder.reset_parameters()
        self.temporal_encoder.reset_parameters()
        self.gnn.reset_parameters()
        self.head.reset_parameters()

    def forward(self, batch: HeteroData, entity_table: NodeType) -> Tensor:
        seed_time = batch[entity_table].seed_time
        x_dict = self.encoder(batch.tf_dict)
        rel_time = self.temporal_encoder(seed_time, batch.time_dict, batch.batch_dict)
        for node_type, t in rel_time.items():
            x_dict[node_type] = x_dict[node_type] + t
        x_dict = self.gnn(x_dict, batch.edge_index_dict)
        return self.head(x_dict[entity_table][: seed_time.size(0)])
