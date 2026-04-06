from __future__ import division
from __future__ import print_function
import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from utils import *
from models import GCNormer
from sklearn.metrics import f1_score
import os
import argparse
from config import Config
import pandas as pd
from collections import deque

def info_nce_loss(z1, z2, temperature=0.07):
    """
    InfoNCE contrastive loss between GCN and Transformer outputs
    """
    batch_size = z1.size(0)

    # Compute positive pair similarity
    pos_sim = F.cosine_similarity(z1, z2, dim=1).unsqueeze(1)

    # Compute negative pair similarity
    z1_expanded = z1.unsqueeze(1)
    z2_expanded = z2.unsqueeze(0)
    neg_sim = F.cosine_similarity(z1_expanded, z2_expanded, dim=2)

    # Remove diagonal elements (positive pairs)
    neg_sim = neg_sim - torch.eye(batch_size, device=z1.device) * 1e9

    # Concatenate positive and negative similarities
    logits = torch.cat([pos_sim, neg_sim], dim=1)
    logits /= temperature

    # Compute InfoNCE loss
    labels = torch.zeros(batch_size, dtype=torch.long, device=z1.device)
    loss = F.cross_entropy(logits, labels)
    return loss

def get_degree_neighbors(adj, eps=1e-12):
    """Compute node degrees (number of neighbors)"""
    N = adj.size(0)
    if adj.is_sparse:
        A = adj.coalesce()
        idx = A.indices()
        row = idx[0].cpu().numpy()
        col = idx[1].cpu().numpy()
        deg = np.bincount(row, minlength=N)
        # Remove self-loops
        self_loops = (row == col)
        if self_loops.any():
            deg = deg - np.bincount(row[self_loops], minlength=N)
        return np.maximum(deg, 0).astype(np.int64)
    else:
        A = adj.detach().cpu().numpy()
        deg = (np.abs(A) > eps).sum(axis=1).astype(np.int64)
        deg = deg - (np.abs(np.diag(A)) > eps).astype(np.int64)
        return np.maximum(deg, 0).astype(np.int64)

def compute_shortest_path(adj_matrix, max_distance=5):
    """
    Compute shortest path distances using BFS
    """
    device = adj_matrix.device
    N = adj_matrix.size(0)

    # Convert to adjacency list for BFS
    if adj_matrix.is_sparse:
        indices = adj_matrix.coalesce().indices()
        adj_list = [[] for _ in range(N)]
        for i, j in indices.t().cpu().numpy():
            adj_list[i].append(j)
    else:
        adj_list = [torch.where(row)[0].tolist() for row in adj_matrix.cpu()]

    # Initialize distance matrix
    dist_matrix = torch.full((N, N), max_distance + 1, dtype=torch.long, device=device)

    # BFS from each node
    for src in range(N):
        visited = {src: 0}
        q = deque([src])

        while q:
            node = q.popleft()
            current_dist = visited[node]

            if current_dist >= max_distance:
                break

            for neighbor in adj_list[node]:
                if neighbor not in visited:
                    visited[neighbor] = current_dist + 1
                    q.append(neighbor)

        # Fill result matrix
        for dst, dist in visited.items():
            dist_matrix[src, dst] = min(dist, max_distance)

    return dist_matrix

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    parse = argparse.ArgumentParser()
    parse.add_argument("--dataset", help="dataset", default="squirrel", type=str)
    parse.add_argument('--alpha', type=float, default=0.2, help='Alpha value for the leaky_relu')
    parse.add_argument('--patience', type=int, default=70, help='Patience value')
    parse.add_argument('--export-struct', action='store_true',
                       help='Export structural analysis CSV to results/<dataset>/')

    args = parse.parse_args()
    config_file = "config/" + str(args.dataset) + ".ini"
    print(config_file)
    config = Config(config_file)
    print(config)

    save_point = os.path.join('../checkpoint', args.dataset)
    cuda = not config.no_cuda and torch.cuda.is_available()

    use_seed = not config.no_seed
    print(f"use_seed:{use_seed}")

    if use_seed:
        np.random.seed(config.seed)

        torch.manual_seed(config.seed)
        if cuda:
            torch.cuda.manual_seed(config.seed)

    else:
        current_seed = np.random.randint(0, 1000)
        np.random.seed(current_seed)
        torch.manual_seed(current_seed)
        if cuda:
            torch.cuda.manual_seed(current_seed)

    data_split_seed = config.seed if use_seed else current_seed
    print(data_split_seed)
    features, labels, idx_train, idx_val, idx_test = load_data(config, data_split_seed=data_split_seed)
    adj = load_graph(args.dataset, config)
    shortest_path_distances = compute_shortest_path(adj, max_distance=config.max_distance)
    print(config.fdim)
    print("l/n")
    print("Shortest path distances shape:", shortest_path_distances.shape)
    print("Shortest path distances:", shortest_path_distances)
    model = GCNormer(
        in_dim=config.fdim,
        hid_dim=config.nhid,
        n_class=config.class_num,
        n_heads=config.nb_heads,
        dropout=config.dropout,
        alpha=args.alpha,
        num_layers=config.num_layers,
        max_distance=config.max_distance
    )

    if cuda:
        model.cuda()
        features = features.cuda()
        adj = adj.cuda()
        shortest_path_distances = shortest_path_distances.cuda()
        labels = labels.cuda()
        idx_train = idx_train.cuda()
        idx_test = idx_test.cuda()
        idx_val = idx_val.cuda()

    optimizer = optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    best_acc = 0
    curr_step = 0
    patience = args.patience

    for epoch in range(config.epochs):
        print(epoch)
        model.train()
        optimizer.zero_grad()

        output, natt,channelatt, gcno, transo, reconstructed_input = model(features, adj,shortest_path_distances)

        gcn_output = gcno[-1].squeeze()
        trans_output = transo[-1].squeeze()

        info_nce = info_nce_loss(gcn_output, trans_output)
        train_loss = F.nll_loss(output[idx_train], labels[idx_train])
        reconstruction_loss = F.mse_loss(reconstructed_input, features)
        total_loss = train_loss + config.recon_loss_weight*reconstruction_loss + config.info_nce_weight*info_nce
        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            output,natt,channelatt, gcno, transo, _ = model(features, adj,shortest_path_distances)
            val_acc = accuracy(output[idx_val], labels[idx_val])

        epsilon = 1e-4
        if val_acc - best_acc > epsilon:
            best_acc = val_acc
            best_model = model.state_dict()
            curr_step = 0
        else:
            curr_step += 1
            if curr_step >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

        train_acc = accuracy(output[idx_train], labels[idx_train])
        if epoch % 2 == 0:
            print(f"Epoch {epoch:03d} | Total Loss: {total_loss.item():.4f} | "
                f"Train Acc: {train_acc:.4f} | "
                f"Val Acc: {val_acc:.4f}")

    model.load_state_dict(best_model)
    model.eval()

    with torch.no_grad():
        output, node_att_weights, channel_weights, gcno, transo, _ = model(features, adj, shortest_path_distances)
        test_acc = accuracy(output[idx_test], labels[idx_test])
        preds = output[idx_test].argmax(dim=1)
        macro_f1 = f1_score(labels[idx_test].cpu(), preds.cpu(), average='macro')

    print("\n" + "="*30)
    print(f"FINAL TEST ACCURACY: {test_acc:.4f}")
    print(f"FINAL MACRO-F1:      {macro_f1:.4f}")
    print("="*30)

    if args.export_struct:
        # Export structure analysis data to CSV
        node_att_np = node_att_weights.squeeze().detach().cpu().numpy()
        w_gcn = node_att_np[:, 0]
        w_trans = node_att_np[:, 1]

        deg = get_degree_neighbors(adj)

        # Core nodes: top-M nodes with highest degree
        M = 20 if len(deg) >= 20 else max(1, len(deg)//10)
        core_nodes = np.argsort(-deg)[:M]
        dist_np = shortest_path_distances.detach().cpu().numpy()
        d_to_core = dist_np[:, core_nodes].min(axis=1).astype(np.int64)

        raw_df = pd.DataFrame({
            'node_id': np.arange(len(w_trans)),
            'w_gcn': w_gcn,
            'w_trans': w_trans,
            'degree': deg,
            'dist_to_core': d_to_core,
            'label': labels.cpu().numpy()
        })

        results_dir = f"../results/{args.dataset}"
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)

        csv_path = os.path.join(results_dir, f"struct_analysis_{args.dataset}.csv")
        raw_df.to_csv(csv_path, index=False)
        print(f"\n[INFO] Structure analysis data exported to: {csv_path}")
