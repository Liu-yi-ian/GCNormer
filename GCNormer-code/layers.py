import math
import torch
import torch.nn as nn
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
import torch.nn.functional as F


class GraphConvolution(Module):

    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        self.relu = nn.ReLU()
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input, adj):
        support = torch.mm(input, self.weight)
        output = torch.spmm(adj, support)
        if self.bias is not None:
            return self.relu(output + self.bias)
        else:
            return self.relu(output)

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'


class SelfAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, dropout, alpha, max_distance=6):
        super(SelfAttentionLayer, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.dropout = dropout
        self.alpha = alpha
        self.leakyrelu = nn.LeakyReLU(self.alpha)
        self.max_distance = max_distance

        # Learnable SPD bias parameter
        self.spd_bias = nn.Parameter(torch.zeros(max_distance + 2))

        # Q/K/V projection matrices
        self.W_Q = nn.Linear(in_dim, out_dim)
        self.W_K = nn.Linear(in_dim, out_dim)
        self.W_V = nn.Linear(in_dim, out_dim)
        self.beta = nn.Parameter(torch.Tensor([1.0]))

        # Initialization
        nn.init.xavier_normal_(self.W_Q.weight)
        nn.init.xavier_normal_(self.W_K.weight)
        nn.init.xavier_normal_(self.W_V.weight)
        nn.init.zeros_(self.spd_bias)

    def forward(self, h, adj, shortest_path_distances):
        """
        h: Node features [N, in_dim]
        adj: Adjacency matrix [N, N]
        shortest_path_distances: Precomputed SPD matrix [N, N]
        """
        N = h.size(0)

        # Project to Q/K/V
        Q = self.W_Q(h)
        K = self.W_K(h)
        V = self.W_V(h)

        # Compute base attention scores
        attn_scores = Q @ K.transpose(-2, -1) / (self.out_dim ** 0.5)

        # Add SPD bias
        spd_indices = torch.clamp(shortest_path_distances, 0, self.max_distance+1).long()
        spd_bias = self.spd_bias[spd_indices]
        attn_scores = attn_scores + spd_bias

        # Add adjacency matrix guidance
        attn_scores = self.leakyrelu(attn_scores) + adj * self.beta

        # Compute attention weights
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = F.dropout(attn_weights, self.dropout, training=self.training)

        # Aggregate features
        h_prime = attn_weights @ V

        return h_prime
