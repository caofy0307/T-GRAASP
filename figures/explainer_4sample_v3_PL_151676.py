#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Load a pretrained model and run one epoch to extract lin1 gradient x input attributions."""
import torch
torch.cuda.set_device(1)
import argparse
import os
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy
import numpy as np
import pandas

import torch.nn.functional as F
from torch.nn import Sequential, Linear, SELU, CrossEntropyLoss, Module, ModuleList
from torch.nn.utils import clip_grad_value_
from math import e
import scipy.sparse as sp
from scipy.sparse import coo_matrix
from sklearn.metrics import (accuracy_score, normalized_mutual_info_score,
                              adjusted_rand_score, roc_auc_score,
                              average_precision_score, pairwise_distances)
from sklearn.preprocessing import label_binarize

import os.path as osp
from typing import List, Optional

from torch_geometric.data import Data
from torch_geometric.utils import (to_dense_batch, to_dense_adj, dense_to_sparse,
                                   negative_sampling, remove_self_loops)
from torch_geometric.nn import (knn_graph, GINConv, GraphNorm, GAE, VGAE,
                                 DMoNPooling, EdgePooling, MessageNorm)
from torch_geometric.nn.inits import reset
from torch_geometric.nn.dense.mincut_pool import _rank3_trace
from torch_geometric.utils import erdos_renyi_graph, unbatch

# ── project-local imports ────────────────────────────────────────────────────
sys.path.insert(0, '/home/ubuntu/sda1/qiyuan/fengyang/T-GRAASP/')
from scripts.CustomFunc import onehot_to_label, sqrtm
from scripts.SGWTConv import SGWTConv
from scripts.sqrtm import sqrtm as sqrtm2
from scripts.CustomFunc import scale, dropout_edge
from sparselinear import SparseLinear
from torch_geometric.nn import MessagePassing

# ── constants new attribution / pretrained model config ─────────────────────────────────────────────────
EPS      = 1e-15
MAX_LOGSTD = 10
MAX      = 10.
MIN      = -10.

RAW_DIR  = '/home/ubuntu/sda1/qiyuan/fengyang/SGE2/raw/'
OUT_DIR  = '/home/ubuntu/sda1/qiyuan/fengyang/soft_final/Rebuttle/tmp/tmp_out'
ATTR_SAVE_DIR = os.path.join(OUT_DIR, "attribution_151676_4sample_v3_PL")
# fixed path to the pretrained model
PRETRAIN_MODEL_PATH = "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/Rebuttle/tmp/test_4sample/archive/v2_20260925/best_model_PL.pkl"
PPI_PATH = '/home/ubuntu/sda1/qiyuan/fengyang/ARVGA/PPI/PPI.connect1_400.txt'
SAMPLE_ID = "151676"
N_EPOCHS  = 2000
# only run one epoch; fix epoch=1 as the attribution epoch
ATTR_SAVE_EPOCH = 1
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(ATTR_SAVE_DIR, exist_ok=True)

# global cache: temporarily store each epoch's lin1-layer gradient × input attribution results
GLOBAL_LIN1_ATTR = None

# ─────────────────────────────────────────────────────────────────────────────
#  Utility functions
# ─────────────────────────────────────────────────────────────────────────────

def sparse2tuple(sparse_mx):
    if not sp.isspmatrix_coo(sparse_mx):
        sparse_mx = coo_matrix(sparse_mx)
    coords = np.vstack((sparse_mx.row, sparse_mx.col)).transpose()
    values = sparse_mx.data
    shape  = sparse_mx.shape
    return coords, values, shape


def torch_delete(tensor, index, dim=0):
    mask   = torch.ones(tensor.size(0), dtype=torch.bool).to(device)
    mask[index] = False
    index1 = torch.unique(mask.nonzero().squeeze(dim=1))
    return torch.index_select(tensor, 0, index1)


def edge_sampling(pos_edge, pos_edge_index, test_edge_index):
    edge_false = negative_sampling(pos_edge.T)
    N  = edge_false.size(1)
    random_indices = torch.randperm(N)
    N1 = pos_edge_index.size(1)
    N2 = test_edge_index.size(1)
    index1 = random_indices[:N1]
    index2 = random_indices[N1:N1 + N2]
    train_edge_false = edge_false[:, index1].to(device)
    test_edge_false  = edge_false[:, index2].to(device)
    return train_edge_false, test_edge_false


def train_test_split(adj_values, test_ratio=0.1):
    edges_single = torch.tensor(sparse2tuple(sp.triu(adj_values))[0],
                                dtype=torch.int64).to(device)
    edges_double = torch.tensor(sparse2tuple(adj_values)[0],
                                dtype=torch.int64).to(device)
    if test_ratio > 1:
        test_ratio = test_ratio / edges_single.shape[0]
    num_test      = int(np.floor(edges_single.shape[0] * test_ratio))
    all_edges_idx = torch.randperm(edges_single.shape[0])
    test_edges_idx = all_edges_idx[:num_test]
    test_edges  = edges_single[test_edges_idx].T
    train_edges = torch_delete(edges_single, test_edges_idx, dim=0).T
    train_edge_false, test_edge_false = edge_sampling(edges_single, train_edges, test_edges)
    return edges_single, train_edges, test_edges, train_edge_false, test_edge_false


def SGEDataset(id: str, raw_dir: str, test_ratio, randomize_adj=False):
    sample_id = id if isinstance(id, str) else id[0]
    print(f'  sample ID: {sample_id}')

    nodes = pandas.read_csv(f'{raw_dir}/{sample_id}_hvg_counts.txt',
                            sep=' ', header=0, index_col=0)
    x = torch.tensor(nodes.values, dtype=torch.float).transpose(0, 1)

    node_label    = pandas.read_csv(f'{raw_dir}/{sample_id}_truth.txt',
                                    sep=' ', header=0, index_col=0)
    node_celltype = node_label['layer'].values.tolist()
    y = torch.tensor(node_celltype, dtype=torch.float32)
    j = torch.where(~torch.isnan(y))
    y  = y[j].long()
    yy = torch.nn.functional.one_hot(y)
    x_valid = x[j]

    pos   = pandas.read_csv(f'{raw_dir}/{sample_id}_position.txt',
                            sep=' ', header=0, index_col=0)
    coord = torch.tensor(pos.iloc[:, [4, 5]].values, dtype=torch.float32)
    dst   = torch.tensor(pairwise_distances(coord[j], metric='euclidean'))
    cut   = torch.sort(dst[:, 100])[0][6] + 5
    adj   = (dst < cut).int()

    if randomize_adj:
        print("  ⚠️  Adjacency matrix is randomly permuted (negative control).")
        num_nodes = adj.size(0)
        perm = torch.randperm(num_nodes)
        adj = adj[perm, :][:, perm]

    pos_edge, train_edges, test_edges, train_edge_false, test_edge_false = \
        train_test_split(adj, test_ratio=test_ratio)

    edge_weight1 = torch.ones_like(train_edges[0])
    edge_weight2 = torch.ones_like(test_edges[0])
    batch = torch.zeros(adj.size(0))

    g = Data(
        x=x[j],
        y=y,
        train_edge_index=train_edges,
        test_edge_index=test_edges,
        pos_edge=pos_edge,
        neg_edge=test_edge_false,
        train_edge_weight=edge_weight1,
        test_edge_weight=edge_weight2,
        batch=batch,
    )

    return g, adj


def SGEDataset1(id: str, raw_dir: str):
    data_list = []
    for i in id:
        print(f'sample ID: {i}')
        nodes = pandas.read_csv(f'{raw_dir}/{i}_hvg_data.txt', sep=' ', header=0,index_col=0)
        x = torch.tensor(nodes.values, dtype=torch.float).transpose(0, 1)
        node_id = nodes.columns.values
        node_label = pandas.read_csv(f'{raw_dir}/{i}_meta.txt', sep=' ', header=0,index_col=0)
        y = torch.tensor(node_label['integrated_snn_res.0.4'], dtype=torch.float32)
        j = torch.where(~torch.isnan(y))
        y = y[j].long()
        g = Data(x=x[j],y=y)
        data_list.append(g)
        # adj_list.append(adj)
    return data_list
        


# ─────────────────────────────────────────────────────────────────────────────
#  Model definitions  (identical to original notebook)
# ─────────────────────────────────────────────────────────────────────────────

class ResNet(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
    def forward(self, inputs):
        return self.module(inputs) + inputs


class FixedSparseEdgeConv(MessagePassing):
    def __init__(self, in_channels, out_channels, connect):
        super().__init__(aggr='max')
        self.out_dim = out_channels
        self.lin1 = SparseLinear(2 * in_channels, in_channels, connectivity=connect)
        self.lin2 = Linear(in_channels, out_channels)
        # four attribution caches + raw sparse weight cache
        self.lin1_attr_buffer = []          # lin1_out * grad(lin1_out)
        self.lin1_grad_abs_buffer = []      # |grad(lin1_out)|
        self.concat_input_attr_buffer = []  # out_cat * grad(out_cat)
        self.concat_grad_abs_buffer = []     # |grad(out_cat)|
        self.lin1_sparse_weight_raw = None   # raw torch sparse tensor, no conversion

    def forward(self, x, edge_index, edge_weight):
        return self.propagate(edge_index, x=x, edge_weight=edge_weight)

    def message(self, x_i, x_j, edge_weight):
        out_cat = torch.cat([x_i, x_j], dim=1)
        lin1_out = self.lin1(out_cat)
        print(f"[Debug Message] edges in this batch: {lin1_out.shape[0]}")

        # ========== Hook 1: lin1_out ==========
        def lin1_grad_hook(grad_tensor):
            attr = (lin1_out.detach() * grad_tensor.detach()).cpu()
            self.lin1_attr_buffer.append(attr.numpy())
            grad_abs = torch.abs(grad_tensor.detach()).cpu()
            self.lin1_grad_abs_buffer.append(grad_abs.numpy())
            print(f"[Hook-lin1] captured one batch shape={attr.shape}, total:{len(self.lin1_attr_buffer)}")

        # ========== Hook 2: raw concatenated input out_cat ==========
        def concat_grad_hook(grad_tensor):
            attr = (out_cat.detach() * grad_tensor.detach()).cpu()
            self.concat_input_attr_buffer.append(attr.numpy())
            grad_abs = torch.abs(grad_tensor.detach()).cpu()
            self.concat_grad_abs_buffer.append(grad_abs.numpy())
            print(f"[Hook-concat] captured one batch shape={attr.shape}, total:{len(self.concat_input_attr_buffer)}")

        if torch.is_grad_enabled():
            lin1_out.retain_grad()
            lin1_out.register_hook(lin1_grad_hook)
            out_cat.retain_grad()
            out_cat.register_hook(concat_grad_hook)

        # only cache the raw sparse weight tensor; no conversion
        if self.lin1_sparse_weight_raw is None:
            self.lin1_sparse_weight_raw = self.lin1.weight.cpu()

        out = F.relu(lin1_out) + x_i
        out = self.lin2(out)
        n_h  = edge_weight.size(1)
        s_h  = self.out_dim // n_h
        out  = torch.matmul(out.view(-1, s_h, n_h), edge_weight)
        return out.view(-1, n_h * s_h)

    def get_all_four_attr(self):
        lin1_full = np.concatenate(self.lin1_attr_buffer, axis=0) if len(self.lin1_attr_buffer) else None
        lin1_gradabs_full = np.concatenate(self.lin1_grad_abs_buffer, axis=0) if len(self.lin1_grad_abs_buffer) else None
        concat_full = np.concatenate(self.concat_input_attr_buffer, axis=0) if len(self.concat_input_attr_buffer) else None
        concat_gradabs_full = np.concatenate(self.concat_grad_abs_buffer, axis=0) if len(self.concat_grad_abs_buffer) else None
        sparse_tensor = self.lin1_sparse_weight_raw

        self.lin1_attr_buffer.clear()
        self.lin1_grad_abs_buffer.clear()
        self.concat_input_attr_buffer.clear()
        self.concat_grad_abs_buffer.clear()
        return lin1_full, lin1_gradabs_full, concat_full, concat_gradabs_full, sparse_tensor


class FullEdgeConv(MessagePassing):
    def __init__(self, in_channels, out_channels):
        super().__init__(aggr='mean')
        self.out_dim = out_channels
        self.lin1 = Linear(2 * in_channels, in_channels)
        self.lin2 = Linear(in_channels, out_channels)
    def forward(self, x, edge_index, edge_weight):
        return self.propagate(edge_index, x=x, edge_weight=edge_weight)
    def message(self, x_i, x_j, edge_weight):
        out = torch.cat([x_i, x_j], dim=1)
        out = F.relu(self.lin1(out)) + x_i
        out = self.lin2(out)
        n_h = edge_weight.size(1)
        s_h = self.out_dim // n_h
        out = torch.matmul(out.view(-1, s_h, n_h), edge_weight)
        return out.view(-1, n_h * s_h)


class PPIEdgeConv(FixedSparseEdgeConv):
    def __init__(self, in_channels, out_channels, connect,
                 pi=None, dropout=None, k=None, n_heads=2):
        super().__init__(in_channels, out_channels, connect)
        self.pi = pi; self.dropout = dropout; self.k = k
        self.n_heads = n_heads
        self.head_size = out_channels // n_heads
        self.d_k  = out_channels
        self.qnet = Sequential(
            SparseLinear(2 * in_channels, in_channels, connectivity=connect),
            Linear(in_channels, out_channels))
        self.knet = Sequential(
            SparseLinear(2 * in_channels, in_channels, connectivity=connect),
            Linear(in_channels, out_channels))
        
        # new: cache the edge_index used in the current forward pass
        self.current_edge_index = None

    def reshape(self, e):
        new_shape = e.size()[:-1] + (self.n_heads, self.head_size)
        return e.view(*new_shape)

    def forward(self, x, edge_index, batch=None):
        if self.k is None:
            n = x.size(0)
            edge_index = torch.zeros(2, 0, dtype=torch.long, device=x.device)
            for v in unbatch(torch.arange(n, device=x.device), batch):
                # ========= replacement: fully connected graph, replaces erdos_renyi_graph =========
                # generate all pairwise combinations, no self-loops
                nodes_v = v
                num_v = len(nodes_v)
                src_all = []
                dst_all = []
                for i in range(num_v):
                    for j in range(num_v):
                        if i != j:
                            src_all.append(nodes_v[i])
                            dst_all.append(nodes_v[j])
                e = torch.stack([torch.tensor(src_all, device=x.device),
                                 torch.tensor(dst_all, device=x.device)], dim=0)
                edge_index = torch.cat([edge_index, e], dim=1)
        if self.pi is None:
            edge_index = knn_graph(x, self.k, batch, loop=False, flow=self.flow)
        edge_index, _ = remove_self_loops(edge_index)
        edge_index, _ = dropout_edge(edge_index, self.dropout, force_undirected=True)
        
        # save the final edge_index used in this forward pass (matches the message batch exactly)
        self.current_edge_index = edge_index.detach().cpu()
        
        x_src, x_dst  = x[edge_index]
        Q = self.reshape(self.qnet(torch.cat([x_src, x_dst], dim=1)))
        K = self.reshape(self.knet(torch.cat([x_src, x_dst], dim=1)))
        edge_weight = torch.matmul(Q, K.permute(0, 2, 1)) / torch.tensor(self.d_k).sqrt()
        return super().forward(x, edge_index, edge_weight)


class DynamicEdgeConv(FullEdgeConv):
    def __init__(self, in_channels, out_channels, k=4, dropout=0.0, n_heads=2):
        super().__init__(in_channels, out_channels)
        self.k = k; self.dropout = dropout; self.n_heads = n_heads
        self.head_size = out_channels // n_heads
        self.d_k  = out_channels
        self.qnet = Linear(2 * in_channels, out_channels)
        self.knet = Linear(2 * in_channels, out_channels)
    def reshape(self, e):
        return e.view(e.size()[:-1] + (self.n_heads, self.head_size))
    def forward(self, x, edge_index, batch=None):
        edge_index = knn_graph(x, self.k, batch, loop=False, flow=self.flow)
        edge_index, _ = dropout_edge(edge_index, self.dropout, force_undirected=True)
        x_src, x_dst = x[edge_index]
        Q = self.reshape(self.qnet(torch.cat([x_src, x_dst], dim=1)))
        K = self.reshape(self.knet(torch.cat([x_src, x_dst], dim=1)))
        edge_weight = torch.matmul(Q, K.permute(0, 2, 1)) / torch.tensor(self.d_k).sqrt()
        return super().forward(x, edge_index, edge_weight)


class STx_encoder(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels,
                 m, l, connect, pi, n_heads, K):
        super().__init__()
        torch.manual_seed(12345)
        self.n_heads = n_heads
        self.conv0   = SGWTConv(in_channels, hidden_channels, K, normalization="rw")
        self.norm1   = GraphNorm(hidden_channels)
        self.conv1   = SGWTConv(in_channels + hidden_channels, hidden_channels,
                                K, normalization="rw")
        self.fc1 = Sequential(Linear(hidden_channels, m * 16), SELU(),
                              Linear(m * 16, m * 4),   SELU(),
                              Linear(m * 4,  m))
        self.conv2 = PPIEdgeConv(in_channels, hidden_channels, connect,
                                 pi=pi, k=None, dropout=0.0, n_heads=n_heads)
        self.conv3 = DynamicEdgeConv(hidden_channels, hidden_channels,
                                     k=3, dropout=0.1, n_heads=n_heads)
        self.fc2 = Sequential(Linear(hidden_channels, hidden_channels // 2),  SELU(),
                              Linear(hidden_channels // 2, hidden_channels // 4), SELU(),
                              Linear(hidden_channels // 4, out_channels))
        self.fc3 = Sequential(Linear(hidden_channels, hidden_channels * 2),  SELU(),
                              Linear(hidden_channels * 2, hidden_channels * 4), SELU(),
                              Linear(hidden_channels * 4, out_channels * l))

    def forward(self, x, edge_index, edge_weight, batch,
                mask: Optional[torch.Tensor] = None):
        edge_index = knn_graph(x, 3, batch, loop=False) \
            if edge_index is None else edge_index
        u = self.conv0(x, edge_index, edge_weight, batch)
        u = self.norm1(u, batch)
        u = self.fc1(u)
        S = u.softmax(dim=-1)
        S = S.unsqueeze(0) if S.dim() == 2 else S
        x, _ = to_dense_batch(x, batch)
        (batch_size, num_nodes, _) = x.size()
        if mask is not None:
            mask = mask.view(batch_size, num_nodes, 1).to(x.dtype)
            x, S = x * mask, S * mask
        x     = torch.matmul(S.transpose(1, 2), x)
        x     = x.transpose(1, 2) / torch.sum(S, dim=1, keepdim=True).clamp(min=1.)
        batch = torch.tensor(range(S.size(0)), device=S.device)
        batch = batch.repeat_interleave(S.size(2))
        x     = x.view(-1, x.size(2)).t()
        S     = S.view(-1, S.size(2))
        mu    = x
        x     = self.conv2(x, _, batch)
        y     = self.conv3(x, _, batch)
        z     = x + y
        return u, mu, self.fc2(z), self.fc3(z), edge_index, batch


class STx_discriminator(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        torch.manual_seed(54321)
        self.conv = GINConv(Sequential(Linear(in_channels, hidden_channels),
                                       SELU(),
                                       Linear(hidden_channels, hidden_channels)))
        self.fc   = Sequential(Linear(hidden_channels, hidden_channels // 3),
                               SELU(),
                               Linear(hidden_channels // 3, out_channels))
    def forward(self, z, edge_index, batch):
        edge_index = knn_graph(z, 4, batch, loop=False) \
            if edge_index is None else edge_index
        z = self.conv(z, edge_index)
        return self.fc(z)


class STx_ARGA(GAE):
    def __init__(self, encoder, discriminator, decoder=None):
        super().__init__(encoder, decoder)
        self.discriminator = discriminator
        self.criterion     = CrossEntropyLoss()
        reset(self.discriminator)

    def recon_loss(self, z, pos_edge, pos_edge_index,
                   pos_edge_index1, neg_edge_index=None):
        pos_loss = -torch.log(self.decoder(z, pos_edge_index, sigmoid=True) + EPS).mean()
        if neg_edge_index is None:
            neg_edge_index, _ = edge_sampling(pos_edge, pos_edge_index, pos_edge_index1)
        neg_loss = -torch.log(
            1 - self.decoder(z, neg_edge_index, sigmoid=True) + EPS).mean()
        return pos_loss + neg_loss

    def reset_parameters(self):
        super().reset_parameters()
        reset(self.discriminator)

    def reg_loss(self, z, edge_index, batch):
        real      = torch.sigmoid(self.discriminator(z, edge_index, batch))
        return -torch.log(real + EPS).mean()

    def discriminator_loss(self, z, edge_index, batch):
        real      = torch.sigmoid(self.discriminator(torch.randn_like(z), edge_index, batch))
        fake      = torch.sigmoid(self.discriminator(z.detach(), edge_index, batch))
        real_loss = -torch.log(real + EPS).mean()
        fake_loss = -torch.log(1 - fake + EPS).mean()
        return real_loss + fake_loss


class STx_ARGVA(STx_ARGA):
    def __init__(self, encoder, discriminator, decoder=None, l=1):
        super().__init__(encoder, discriminator, decoder)
        self.l = l

    def reparameterize(self, s, mu, A):
        z = torch.matmul(s, mu)
        if self.training:
            C = torch.Tensor(onehot_to_label(s.t().cpu()).values).int().view(-1)
            z = torch.cat([
                torch.matmul(torch.randn(1, self.l, device=mu.device),
                             A[C[i]].view(self.l, -1))
                for i in range(s.size(0))
            ]) + z
        return z

    def encode(self, s, x, edge_index, edge_weight, batch, mask):
        (self.__u__, self.__m__, self.__v__,
         self.__A__, self.__e__, self.__b__) = \
            self.encoder(x, edge_index, edge_weight, batch, mask)
        self.__A__ = self.__A__.clamp(min=MIN, max=MAX)
        self.__logstd__ = torch.cat([
            torch.matmul(self.__A__[i].view(self.l, -1).t(),
                         self.__A__[i].view(self.l, -1)).diag().view(1, -1)
            for i in range(self.__m__.size(0))
        ]).log()
        S = self.__u__.softmax(dim=-1)
        self.__adj__  = to_dense_adj(self.__e__)
        self.__adj1__ = torch.matmul(torch.matmul(S.t(), self.__adj__), S)
        s = S if s is None else s
        z = self.reparameterize(s, self.__v__, self.__A__)
        return z, self.__b__

    def cluster_loss(self, u=None, y=None):
        u = self.__u__ if u is None else u
        k = u.size(1)
        s = u.softmax(dim=-1)
        degrees    = torch.einsum('ijk->ik', self.__adj__).t()
        m          = torch.einsum('ij->', degrees)
        ca         = torch.matmul(s.t(), degrees)
        cb         = torch.matmul(degrees.t(), s)
        normalizer = torch.matmul(ca, cb) / 2 / m
        decompose  = self.__adj1__ - normalizer
        spectral_loss = -_rank3_trace(decompose) / 2 / m
        spectral_loss = torch.mean(spectral_loss)
        ss        = torch.matmul(s.t(), s)
        i_s       = torch.eye(k).type_as(ss)
        ortho_loss  = torch.norm(
            ss / torch.norm(ss, dim=(-1, -2), keepdim=True) -
            i_s / torch.norm(i_s), dim=(-1, -2))
        ortho_loss  = torch.mean(ortho_loss)
        cluster_loss = (torch.norm(torch.einsum('ij->i', ss)) /
                        self.__adj__.size(1) * torch.norm(i_s) - 1)
        out = cluster_loss + ortho_loss + spectral_loss
        if y is not None:
            out = out + F.cross_entropy(u, y)
        return out

    def kl_loss(self, mu=None, logstd=None):
        mu     = self.__v__      if mu     is None else mu
        logstd = self.__logstd__ if logstd is None else logstd.clamp(max=MAX_LOGSTD)
        return -0.5 * torch.mean(
            torch.sum(1 + 2 * logstd - mu ** 2 - logstd.exp() ** 2, dim=1))


# ─────────────────────────────────────────────────────────────────────────────
#  Evaluation helper
# ─────────────────────────────────────────────────────────────────────────────

def cal_auc_ap_acc(sampling_n, edge_index, z, adj, neg_edge_index):
    preds = torch.tensor([adj[src, dst].item()
                          for src, dst in zip(edge_index[0], edge_index[1])]).to(device)
    if neg_edge_index is None:
        neg_edge_index = negative_sampling(edge_index=edge_index, num_nodes=z.size(0))
        neg_edge_index, _ = remove_self_loops(neg_edge_index)
    preds_neg = torch.tensor([adj[src, dst].item()
                               for src, dst in zip(neg_edge_index[0], neg_edge_index[1])]).to(device)
    preds_all  = torch.cat([preds, preds_neg]).detach().cpu()
    labels_all = torch.cat([torch.ones(len(preds)), torch.zeros(len(preds_neg))]).cpu()
    roc_score  = roc_auc_score(labels_all, preds_all)
    ap         = average_precision_score(labels_all, preds_all)
    acc        = accuracy_score(labels_all, numpy.round(preds_all))
    return [roc_score], [ap], [acc]


### Explain the importance of z
def compute_pos_edge_z_importance(z, pos_edge_index, strategy="gradxinput"):
    """
    z: Tensor [num_nodes, z_dim], used as the gradient leaf to compute d(score)/dz
    pos_edge_index: LongTensor [2, E]  (positive-edge endpoints)
    strategy:
      - "gradxinput": grad(z) * z (summed over endpoints to the edge)
      - "gradabs": abs(grad(z)) (summed over endpoints to the edge)
    return:
      edge_attr: numpy [E, z_dim]
    """
    assert pos_edge_index is not None
    device = z.device
    z_dim = z.size(1)
    E = pos_edge_index.size(1)

    # compute gradients only w.r.t. z_leaf (no encoder gradient)
    z_leaf = z.detach().requires_grad_(True)

    # attribution result
    edge_attr = torch.zeros((E, z_dim), device=device, dtype=torch.float32)

    for i in range(E):
        u = pos_edge_index[0, i].item()
        v = pos_edge_index[1, i].item()

        # use inner-product logit as the edge score (consistent with InnerProductDecoder's logit)
        score = (z_leaf[u] * z_leaf[v]).sum()

        if z_leaf.grad is not None:
            z_leaf.grad.zero_()

        score.backward()  # the graph is small; no need for retain_graph

        grad_u = z_leaf.grad[u]  # [z_dim]
        grad_v = z_leaf.grad[v]  # [z_dim]

        if strategy == "gradxinput":
            # sum (grad * input) over endpoints to the edge
            edge_attr[i] = grad_u * z_leaf[u] + grad_v * z_leaf[v]
        elif strategy == "gradabs":
            edge_attr[i] = grad_u.abs() + grad_v.abs()
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    return edge_attr.detach().cpu().numpy()

# ─────────────────────────────────────────────────────────────────────────────
#  Training loop (single epoch)
# ─────────────────────────────────────────────────────────────────────────────

def train_epoch(epoch, data, model, discriminator,
                encoder_optimizer, discriminator_optimizer, log_file, run_idx):
    # get the PPI conv layer
    ppi_conv_layer = model.encoder.conv2
    ppi_conv_layer.lin1_attr_buffer.clear()
    print(f"[Global Debug] cleared conv cache, initial cache length:{len(ppi_conv_layer.lin1_attr_buffer)}")

    model.eval()
    discriminator.eval()
    l2_lambda = 0.001
    data      = data.to(device)

    need_attr = (epoch == ATTR_SAVE_EPOCH)
    with torch.enable_grad():
        z, _ = model.encode(None, data.x, data.train_edge_index, None, None, None)
        print(f"[Encode Debug] encoding done, z shape={z.shape}")

    import numpy as np

    # ... z is already computed inside train_epoch()

    if need_attr:
        # 1) save each node's final embedding (z)
        z_np = z.detach().cpu().numpy()
        npy_name = f"node_embedding_z_run{run_idx}_epoch{epoch}.npy"
        np.save(os.path.join(ATTR_SAVE_DIR, npy_name), z_np)
        print(f"[Saved] {npy_name} shape={z_np.shape}")

        # 2) save each node's initial input features (data.x)
        x_np = data.x.detach().cpu().numpy()
        x_name = f"node_input_x_run{run_idx}_epoch{epoch}.npy"
        np.save(os.path.join(ATTR_SAVE_DIR, x_name), x_np)
        print(f"[Saved] {x_name} shape={x_np.shape}")

    w = model.__u__
    cl = w.cpu().softmax(dim=-1)

    # ========== backprop the discriminator separately, separating the graph so it does not pollute the encoder gradient ==========
    for _ in range(5):
        discriminator_optimizer.zero_grad()
        disc_loss = model.discriminator_loss(z.detach(), None, None)
        disc_loss.backward()  # no retain_graph; detach cuts the gradient flow to the encoder
        # discriminator_optimizer.step() # inference: do not update weights

    # ========== the encoder's single global backward (only this triggers the lin1 hooks) ==========
    reg_loss   = model.reg_loss(z, None, None)
    recon_loss = model.recon_loss(z, data.pos_edge, data.train_edge_index, data.test_edge_index, None)
    clast_loss = model.cluster_loss(None, None)
    kl         = (1 / data.num_nodes) * model.kl_loss()

    loss = reg_loss + 10 * recon_loss + clast_loss + kl
    print(f"[Loss Debug] total loss: {loss.item()}")

    # L2 regularization
    l2_reg = torch.tensor(0., requires_grad=True, device=device)
    for name, param in model.encoder.named_parameters():
        if 'bias' not in name:
            l2_reg = l2_reg + torch.norm(param, p=2)
    loss = loss + l2_lambda * l2_reg

    encoder_optimizer.zero_grad()
    # the single global backward; all intermediate-layer hooks fire only here
    loss.backward()
    clip_grad_value_(model.encoder.parameters(), .1)
    # encoder_optimizer.step() # inference: do not update weights

    import pickle

    if need_attr:
        lin1_attr_np, lin1_gradabs_np, concat_attr_np, concat_gradabs_np, sparse_w_tensor = ppi_conv_layer.get_all_four_attr()
        edge_index_tensor = ppi_conv_layer.current_edge_index
        edge_index_np = edge_index_tensor.numpy()

        run_str = f"run{run_idx}_epoch{epoch}"
        csv_files = [
            ("lin1_attr_grad_input", lin1_attr_np),
            ("lin1_grad_abs", lin1_gradabs_np),
            ("concat_input_attr_grad_input", concat_attr_np),
            ("concat_grad_abs", concat_gradabs_np)
        ]
        import pandas as pd
        for prefix, mat in csv_files:
            if mat is not None and mat.shape[0] > 0:
                save_name = f"{prefix}_{run_str}.csv"
                save_path = os.path.join(ATTR_SAVE_DIR, save_name)
                pd.DataFrame(mat).to_csv(save_path, index=False, header=False)
                print(f"[Saved CSV] {prefix} shape={mat.shape} -> {save_path}")
            else:
                print(f"[Warning] {prefix} cache is empty")

        # save the edge index
        edge_save_name = f"conv_edge_index_{run_str}.npy"
        edge_save_path = os.path.join(ATTR_SAVE_DIR, edge_save_name)
        np.save(edge_save_path, edge_index_np)
        print(f"[Saved Edge Index] shape={edge_index_np.shape} -> {edge_save_path}")

        # pickle the raw sparse tensor; no need to densify
        if sparse_w_tensor is not None:
            pkl_name = f"lin1_sparse_weight_raw_{run_str}.pkl"
            pkl_path = os.path.join(ATTR_SAVE_DIR, pkl_name)
            with open(pkl_path, "wb") as f:
                pickle.dump(sparse_w_tensor, f)
            print(f"[Saved Sparse Weight Pickle] -> {pkl_path}")
        
        # ========== Step 1: importance of z (each dimension) for edge scores on positive edges (two strategies) ==========
    # select positive edges: use test_edge_index (you can also use train_edge_index)
    pos_edge_index = torch.cat([data.train_edge_index, data.test_edge_index], dim=1)  # [2, E]

    # ensure z is deterministic for attribution (reparameterize adds no noise under eval)
    # z was already computed above under with torch.enable_grad(); here convert it to a fixed z under no_grad
    z_fixed = z.detach()

    # strategy 1: grad * input
    edge_attr_gradxinput = compute_pos_edge_z_importance(
        z_fixed, pos_edge_index, strategy="gradxinput"
    )
    np.save(
        os.path.join(ATTR_SAVE_DIR, f"edge_z_attr_gradxinput_run{run_idx}_epoch{epoch}.npy"),
        edge_attr_gradxinput
    )
    print("[Saved] edge_z_attr_gradxinput ->", os.path.join(
        ATTR_SAVE_DIR, f"edge_z_attr_gradxinput_run{run_idx}_epoch{epoch}.npy"
    ))

    # strategy 2: |grad|
    edge_attr_gradabs = compute_pos_edge_z_importance(
        z_fixed, pos_edge_index, strategy="gradabs"
    )
    np.save(
        os.path.join(ATTR_SAVE_DIR, f"edge_z_attr_gradabs_run{run_idx}_epoch{epoch}.npy"),
        edge_attr_gradabs
    )
    print("[Saved] edge_z_attr_gradabs ->", os.path.join(
        ATTR_SAVE_DIR, f"edge_z_attr_gradabs_run{run_idx}_epoch{epoch}.npy"
    ))

    # also save the positive-edge index (for easy post-processing alignment)
    np.save(
        os.path.join(ATTR_SAVE_DIR, f"pos_edge_index_run{run_idx}_epoch{epoch}.npy"),
        pos_edge_index.detach().cpu().numpy()
    )
    print("[Saved] pos_edge_index")
    
    
    # the subsequent metric-computation code is unchanged
    ari1 = adjusted_rand_score(onehot_to_label(cl.t()).values.reshape(-1), data.y.cpu())
    acc1 = accuracy_score(data.y.cpu(), onehot_to_label(cl.t()).values.reshape(-1))
    nmi1 = normalized_mutual_info_score(data.y.cpu(),
                                        onehot_to_label(cl.t()).values.reshape(-1))

    adj_pred = model.decoder.forward_all(z)
    _, ap_score1, acc_score1 = cal_auc_ap_acc(
        1, data.test_edge_index, z, adj_pred, data.neg_edge)
    auroc1, _, _ = cal_auc_ap_acc(
        1, data.test_edge_index, z, adj_pred, data.neg_edge)

    auc_val = float(np.mean(auroc1))
    ap_val  = float(np.mean(ap_score1))
    acc_val = float(np.mean(acc_score1))

    log_file.write(','.join(map(str,
        torch.tensor([epoch, loss.item(), reg_loss.item(),
                      recon_loss.item(), clast_loss.item(),
                      ari1, acc1, nmi1, auc_val, ap_val, acc_val, data.x.size(0)]).numpy())))
    log_file.write('\n')

    print(f'  Epoch {epoch:04d} | loss {loss.item():.4f} | '
          f'ARI {ari1:.3f} | ACC {acc1:.3f} | NMI {nmi1:.3f} | '
          f'AUC {auc_val:.3f} | AP {ap_val:.3f}')
    return auc_val
# ─────────────────────────────────────────────────────────────────────────────
#  Single run
# ─────────────────────────────────────────────────────────────────────────────
def run_once(run_idx: int):
    """Load the pretrained model and run a single epoch to extract lin1 gradient × input attributions."""
    global GLOBAL_LIN1_ATTR
    tag = f'run{run_idx}'
    csv_path   = os.path.join(OUT_DIR, f'infer_log_{SAMPLE_ID}_{tag}.csv')
    # no longer train/save a new model; the model save path is commented out
    # model_path = os.path.join(OUT_DIR, f'best_model_knn_noy_{tag}.pkl')

    print(f'\n{"="*60}')
    print(f'  Loading pretrained model: {PRETRAIN_MODEL_PATH}')
    print(f'  single-epoch attribution inference only  | log output -> {csv_path}')
    print(f'{"="*60}')

    # 1. Load the dataset
    d, adj = SGEDataset(
        raw_dir=RAW_DIR, id=SAMPLE_ID, test_ratio=0.1, randomize_adj=False)
    Nv, N = d.x.size()

    # 2. Build the PPI connectivity matrix
    ppi = pandas.read_csv(PPI_PATH, sep=' ', header=None)
    con = ppi.values[:, range(1, 3)].transpose()
    con = torch.tensor(con.astype(int), dtype=torch.long)
    con1 = torch.tensor([numpy.arange(0, N), numpy.arange(0, N)])
    con  = torch.cat([con, con1], dim=1)

    # 3. Initialize the model architecture
    encoder = STx_encoder(in_channels=N, hidden_channels=96, out_channels=16,
                          m=7, l=3, K=3, connect=con, pi=0.75, n_heads=8)
    discriminator_net = STx_discriminator(in_channels=16, hidden_channels=8, out_channels=1)
    model = STx_ARGVA(encoder, discriminator_net, l=3).to(device)

    # 4. Load the pretrained weights (key addition)
    print("Loading pretrained weights...")
    pretrain_state = torch.load(PRETRAIN_MODEL_PATH, map_location=device)
    model.load_state_dict(pretrain_state)
    print("Pretrained weights loaded!")

    # optimizers are only initialized; no parameter updates (used only to backprop the loss)
    discriminator_optimizer = torch.optim.Adam(discriminator_net.parameters(), lr=1e-3)
    encoder_optimizer       = torch.optim.Adam(encoder.parameters(), lr=1e-4)

    # log file
    with open(csv_path, 'w') as f:
        f.write('epoch,loss,reg loss,recon_loss,class loss,ari,acc,nmi,auc,ap,acc1,sample\n')
        # only run one epoch; the epoch number is fixed to 1
        auc = train_epoch(1, d, model, discriminator_net,
                          encoder_optimizer, discriminator_optimizer, f, run_idx)

    print(f'  Run {tag} single-epoch inference done; attribution files saved to {ATTR_SAVE_DIR}')
    print(f'  inference log CSV -> {csv_path}')

# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description='Sequential shuffle experiment (100 runs)')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--start', type=int, default=1,
                       help='First run index (default: 1)')
    group.add_argument('--runs', type=int, nargs='+',
                       help='Specific run indices to execute, e.g. --runs 3 7 15')
    parser.add_argument('--end', type=int, default=100,
                        help='Last run index inclusive (default: 100)')
    parser.add_argument('--gpu', type=int, default=0,
                        help='CUDA device index (default: 0)')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    # ── device setup ─────────────────────────────────────────────
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        device = torch.device(f'cuda:{args.gpu}')
    else:
        device = torch.device('cpu')
    print(f'Using device: {device}')

    # ── determine run indices ─────────────────────────────────────
    if args.runs:
        run_indices = args.runs
    else:
        run_indices = list(range(args.start, args.end + 1))

    print(f'Total runs to execute: {len(run_indices)}  '
          f'(indices: {run_indices[0]} ~ {run_indices[-1]})')

    for idx in run_indices:
        run_once(idx)

    print('\nAll runs completed.')




# ── (4sample_v3) notes ─────────────────────────────────────────────────────────
# This script is derived from explainer_single_v2_PL_151676.py, with only three changes:
#   ATTR_SAVE_DIR       -> attribution_151676_4sample_v3_PL
#   PRETRAIN_MODEL_PATH -> 4-sample shared weights /home/ubuntu/sda1/qiyuan/fengyang/soft_final/Rebuttle/tmp/test_4sample/archive/v2_20260925/best_model_PL.pkl
#   SAMPLE_ID           -> "151676"
# Also removed the example code at the end of the original script that reads files from attribution_lin1: it ran after "All runs completed."
# unconditionally and would always raise FileNotFoundError, ending the process with a traceback (the outputs were actually already fully written).
