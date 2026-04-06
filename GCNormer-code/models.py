import torch.nn as nn
import torch.nn.functional as F
from layers import GraphConvolution, SelfAttentionLayer
import torch

class NodeAttention(nn.Module):
    def __init__(self, in_size, hidden_size=20):
        super(NodeAttention, self).__init__()

        self.project = nn.Sequential(
            nn.Linear(in_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, 1, bias=False)
        )

        # Parameter initialization
        for layer in self.project:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)

        # Learnable temperature parameter
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, z):
        w = self.project(z)
        beta = torch.softmax(w / self.temperature, dim=1)
        return (beta * z).sum(1), beta

class GraphTransformer(nn.Module):
    def __init__(self, in_dim, hid_dim, n_heads, dropout, alpha,max_distance=4):
        super(GraphTransformer, self).__init__()
        self.dropout = dropout
        self.alpha = alpha
        self.attentions = nn.ModuleList([
            SelfAttentionLayer(in_dim, hid_dim, dropout=dropout, alpha=alpha,max_distance=max_distance)
            for _ in range(n_heads)
        ])

    def forward(self, x, adj,shortest_path_distances):
        x = F.dropout(x, self.dropout, training=self.training)
        attention_outputs = [att(x, adj, shortest_path_distances) for att in self.attentions]
        result = torch.mean(torch.stack(attention_outputs, dim=0), dim=0)
        return result

class GCNormer(nn.Module):
    def __init__(self, in_dim, hid_dim, n_class, n_heads, dropout, alpha, num_layers=3, max_distance=4):
        super(GCNormer, self).__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.max_distance =max_distance
        self.alpha = alpha

        # GCN layers
        self.gcn_layers = nn.ModuleList([
            GraphConvolution(in_dim if i == 0 else hid_dim, hid_dim)
            for i in range(self.num_layers)
        ])

        # Graph Transformer layers
        self.trans_layers = nn.ModuleList([
            GraphTransformer(in_dim if i == 0 else hid_dim, hid_dim, n_heads, dropout, alpha, max_distance=max_distance)
            for i in range(self.num_layers)
        ])

        # Channel weights
        self.theta = nn.Parameter(torch.Tensor([0.3]))
        self.beta = nn.Parameter(torch.Tensor([0.7]))

        # Node attention
        self.attention = NodeAttention(hid_dim)

        # Decoder
        self.decoder = GraphDecoder(hid_dim, hid_dim, in_dim, n_heads, dropout, alpha)

        # Classifier
        self.ffn = nn.Sequential(
            nn.Linear(hid_dim, n_class),
            nn.LogSoftmax(dim=1)
        )


    def forward(self, x, adj,shortest_path_distances):
        gcn_outputs = []
        trans_outputs = []

        # First layer
        gcn_out = self.gcn_layers[0](x, adj)
        trans_out = self.trans_layers[0](x, adj,shortest_path_distances)
        gcn_outputs.append(gcn_out)
        trans_outputs.append(trans_out)

        # Intermediate layers
        for layer_idx in range(1, self.num_layers):
            # Weighted fusion (theta for GCN, beta for Transformer)
            fused_input = self.theta * gcn_outputs[-1] + self.beta * trans_outputs[-1]
            gcn_out = self.gcn_layers[layer_idx](fused_input, adj) + gcn_outputs[-1]

            trans_out = self.trans_layers[layer_idx](fused_input, adj,shortest_path_distances) + trans_outputs[-1]

            gcn_outputs.append(gcn_out)
            trans_outputs.append(trans_out)
        final_emb = torch.stack([gcn_outputs[-1], trans_outputs[-1]], dim=1)
        fu_emb, node_att_weights = self.attention(final_emb)

        # Fusion with channel weights
        channel_weights = torch.softmax(torch.stack([self.theta, self.beta]), dim=0)
        fused_emb = channel_weights[0] * gcn_outputs[-1] + channel_weights[1] * trans_outputs[-1]

        combined_emb = fu_emb + fused_emb

        # Classification output
        output = self.ffn(combined_emb)

        # Decoder output
        reconstructed_input = self.decoder(combined_emb,adj,shortest_path_distances)

        return output, node_att_weights, channel_weights, gcn_outputs, trans_outputs, reconstructed_input


class GraphDecoder(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, n_heads, dropout, alpha,max_distance=4):
        super(GraphDecoder, self).__init__()
        self.attentions = nn.ModuleList([
            SelfAttentionLayer(in_dim, hid_dim, dropout=dropout, alpha=alpha,max_distance=max_distance)
            for _ in range(n_heads)
        ])
        self.out_layer = nn.Linear(hid_dim, out_dim)
        self.dropout = dropout

    def forward(self, x, adj, shortest_path_distances):
        x = F.dropout(x, self.dropout, training=self.training)
        attention_outputs = [att(x, adj, shortest_path_distances) for att in self.attentions]
        x = torch.mean(torch.stack(attention_outputs, dim=0), dim=0)
        x = self.out_layer(x)
        return x
