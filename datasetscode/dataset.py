# -*- coding:utf-8 -*-
"""
作者：DELL
日期：2024年04月01日
"""
import os.path
import torch
import numpy as np
import scipy.sparse as sp
import scipy.io as sio
from sklearn.neighbors import kneighbors_graph
from collections import Counter
import hdf5storage
import math
import random


def load_mat(mat_path, topk=10, train_ratio=0.1, generative_adjs=True):
    """
    load dataset
    :param mat_path: str file path
    :param topk: int default 10
    :param train_ratio: float [0,1]
    :return:
        adjs, inputs, labels, train_bool, val_bool, n_view, n_node, n_feats, n_class
    """
    print('=' * 15, 'Load data ', os.path.basename(mat_path), '=' * 15)
    try:
        mat = sio.loadmat(mat_path)
    except:
        mat = hdf5storage.loadmat(mat_path)
    X = mat['X']
    if X.shape[0] == 1:
        X = X[0]  # [n_view,n_nodes,n_feature]
    else:
        X = X[:, 0]
    Y = np.squeeze(mat['Y']) - np.min(mat['Y'])

    labels = Y
    n_class = len(np.unique(labels))
    n_view = X.shape[0]
    n_node = X[0].shape[0]
    inputs = []
    n_feats = []
    if generative_adjs:
        adjs = []
    else:
        adjs = torch.tensor(0.0)

    for i in range(n_view):
        tempX = X[i]
        if sp.isspmatrix(tempX):
            tempX = tempX.toarray()
        inputs.append(torch.from_numpy(tempX.astype(np.float32)).float())
        if generative_adjs:
            if 'cora' in mat_path or 'citeseer' in mat_path or 'pubmed' in mat_path:
                adjs.append(torch.from_numpy(mat['adj']))
            else:
                temp_adj = get_adj_matrix(tempX, topk)
                adjs.append(temp_adj.to_dense().float())
        n_feats.append(len(tempX[0]))
    train_bool, val_bool = generate_permutation(labels, train_ratio)
    labels = torch.from_numpy(labels).long()
    train_bool = torch.from_numpy(train_bool)
    val_bool = torch.from_numpy(val_bool)
    print(f'n_view: {n_view} n_node: {n_node} n_feats: {n_feats} n_class: {n_class}')
    print(f'labels: {labels.shape} train_bool: {train_bool.sum()} val_bool: {val_bool.sum()}')
    return adjs, inputs, labels, train_bool, val_bool, n_view, n_node, n_feats, n_class



def normalize(mx):
    """Row-normalize sparse matrix"""
    rowsum = np.array(mx.sum(1), dtype=np.float32)
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


def get_adj_matrix(X_view, topk):
    """
    get adjacent matrix from x_veiw with knn method.
    :param X_view: [n_nodes, n_features]
    :param topk: int
    :return:
        A_: #[n_nodes,n_nodes] 规范化的邻接矩阵
    """
    temp = kneighbors_graph(X_view, topk)
    temp = sp.coo_matrix(temp)
    temp = temp + temp.T.multiply(temp.T > temp) - temp.multiply(temp.T > temp)
    temp = normalize(temp + sp.eye(temp.shape[0]))
    A_ = sparse_mx_to_torch_sparse_tensor(temp)
    return A_


def generate_permutation(labels_list, ratio):
    """
    generate bool array to show whether to calculate loss
    :param labels_list: List[int]
    :param ratio: float [0,1]
    :return:
        train_bool, val_bool
        note: len(train_bool) == len(val_bool)
    """
    N = len(labels_list)
    each_class_num = dict(Counter(labels_list))
    each_class_labeled_num = {
        label: max(round(each_class_num[label] * ratio), 1)
        for label in each_class_num.keys()
    }

    # shuffle
    data_idx = np.random.permutation(range(N))

    # generate bool array
    train_bool = np.zeros_like(labels_list, dtype=bool)
    for idx in data_idx:
        label = labels_list[idx]
        if each_class_labeled_num[label] > 0:
            each_class_labeled_num[label] -= 1
            train_bool[idx] = True
    val_bool = ~train_bool
    return train_bool, val_bool