import scipy.sparse as sp
import torch
import numpy as np
import os

def accuracy(output, labels):
    preds = output.max(1)[1].type_as(labels)
    correct = preds.eq(labels).double()
    correct = correct.sum()
    return correct / len(labels)

def normalize(mx):
    """Row-normalize sparse matrix"""
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx

def load_data(config, data_split_seed):
    """Load heterophilic dataset"""
    data_path = "../dataset/{}/out1_node_feature_label.txt".format(config.data_set)

    feature_rows = []
    label_rows = []

    with open(data_path, "r") as f:
        for raw_line in f:
            fields = raw_line.strip().split('\t')
            if fields[0] == 'node_id':
                continue

            feature_text = fields[1]
            label_value = int(fields[2])

            feature_items = feature_text.strip().split(',')
            feature_rows.append(feature_items)
            label_rows.append(label_value)

    feature = np.array(feature_rows, dtype=float)

    n = feature.shape[0]
    idx = np.array(list(range(n)))

    if data_split_seed is not None:
        rng = np.random.default_rng(data_split_seed)
        rng.shuffle(idx)
    else:
        rng = np.random.default_rng()
        rng.shuffle(idx)

    train_end = int(n * 0.60)
    val_end = int(n * 0.80)

    idx_train = idx[:train_end]
    idx_val = idx[train_end:val_end]
    idx_test = idx[val_end:]

    idx_train = torch.LongTensor(idx_train)
    idx_val = torch.LongTensor(idx_val)
    idx_test = torch.LongTensor(idx_test)

    labels = torch.LongTensor(label_rows)
    features = sp.csr_matrix(feature, dtype=np.float32)
    features = torch.FloatTensor(np.array(features.todense()))

    return features, labels, idx_train, idx_val, idx_test

def load_graph(dataset, config):
    """Load graph structure for heterophilic datasets"""
    print('Loading {} dataset...'.format(dataset))

    struct_edges = np.genfromtxt(config.structgraph_path, dtype=np.int32)
    sedges = np.array(list(struct_edges), dtype=np.int32).reshape(struct_edges.shape)
    sadj = sp.coo_matrix((np.ones(sedges.shape[0]), (sedges[:, 0], sedges[:, 1])), shape=(config.n, config.n),
                         dtype=np.float32)
    sadj = sadj + sadj.T.multiply(sadj.T > sadj) - sadj.multiply(sadj.T > sadj)
    nsadj = normalize(sadj + sp.eye(sadj.shape[0]))

    nsadj = torch.FloatTensor(np.array(nsadj.todense()))
    return nsadj

