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

def homogeneous_degree(adjs, labels):
	all_view_homo = []
	for i in range(len(adjs)):
		adj = adjs[i]
		xs, ys = torch.where(adj)
		total_edge_num = len(xs)
		homo_edge_num = 0
		for xi, yi in zip(xs, ys):
			if labels[xi] == labels[yi]:
				homo_edge_num += 1
		all_view_homo.append(homo_edge_num / total_edge_num)
	print('homogeneous', all_view_homo, np.mean(all_view_homo))

def homogeneous_sparse(adj, labels):
    xs, ys = adj.coalesce().indices()
    total_edge_num = len(xs)
    homo_edge_num = 0
    for xi, yi in zip(xs, ys):
        if labels[xi] == labels[yi]:
            homo_edge_num += 1
    view =  homo_edge_num / total_edge_num
    print(f'homogeneous degree:{view}')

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
                homogeneous_sparse(temp_adj, torch.from_numpy(labels).long())
                #adjs.append(temp_adj.to_dense().float())
        n_feats.append(len(tempX[0]))
    train_bool, val_bool = generate_permutation(labels, train_ratio)
    labels = torch.from_numpy(labels).long()
    train_bool = torch.from_numpy(train_bool)
    val_bool = torch.from_numpy(val_bool)
    print(f'n_view: {n_view} n_node: {n_node} n_feats: {n_feats} n_class: {n_class}')
    print(f'labels: {labels.shape} train_bool: {train_bool.sum()} val_bool: {val_bool.sum()}')
    return adjs, inputs, labels, train_bool, val_bool, n_view, n_node, n_feats, n_class



def load_batch_mat(mat_path, topk=10, train_ratio=0.1, batch_size=4000, generative_adjs=True) :
    print('=' * 15, 'Load data ', os.path.basename(mat_path), '=' * 15)
    try:
        mat = sio.loadmat(mat_path)
        X = mat['X']
        if X.shape[0] == 1:
            X = X[0]  # [n_view,n_nodes,n_feature]
        else:
            X = X[:,0]
        Y = np.squeeze(mat['Y']) - np.min(mat['Y'])  # [n_nodes]
    except:
        mat = hdf5storage.loadmat(mat_path)
        X = mat['X'].T[0]
        Y = np.squeeze(mat['Y']) - np.min(mat['Y'])

    labels = Y
    n_class = len(np.unique(labels))
    n_view = X.shape[0]
    n_node = X[0].shape[0]
    # shuffle
    data_idx = np.random.permutation(range(len(labels)))
    labels = labels[data_idx]

    if batch_size >= 200:
        batch_num = n_node // batch_size
    else:
        batch_num = batch_size
        z_batch_size = n_node//batch_num
        d_batch_size = n_node/batch_num
        if d_batch_size>z_batch_size:
            batch_size = math.ceil(d_batch_size)
            batch_num -= 1
        else:
            batch_size = z_batch_size

    batch_list = []
    n_feats = []
    for i in range(batch_num):
        inputs = []
        adjs = []
        for v in range(n_view):
            tempX = X[v]
            tempX = tempX[data_idx]
            if sp.isspmatrix(tempX):
                tempX = tempX.toarray()
            par_tempX = tempX[batch_size * i : batch_size * (i + 1),:]
            inputs.append(torch.from_numpy(par_tempX.astype(np.float32)).float())
            adjs.append(get_adj_matrix(par_tempX, topk).to_dense().float())
            if i==0:
                n_feats.append(len(par_tempX[0]))

        batch_labels = labels[batch_size * i : batch_size * (i + 1)]
        batch_train_bool, batch_val_bool = generate_permutation(batch_labels, train_ratio)
        batch_labels, batch_train_bool, batch_val_bool = torch.from_numpy(batch_labels), torch.from_numpy(batch_train_bool), torch.from_numpy(batch_val_bool)
        print(f'labels: {batch_labels.shape} train_bool: {batch_train_bool.sum()} val_bool: {batch_val_bool.sum()}')
        batch_list.append([(inputs,adjs),  [(batch_labels, batch_train_bool, batch_val_bool),torch.tensor(0.0,dtype=inputs[0].dtype)]])

    n_feats_flag =True  if len(n_feats) == 0 else False
    if batch_size * batch_num != n_node:
        inputs = []
        adjs = []
        for v in range(n_view):
            tempX = X[v]
            tempX = tempX[data_idx]
            if sp.isspmatrix(tempX):
                tempX = tempX.toarray()
            par_tempX = tempX[batch_size*batch_num:, :]
            inputs.append(torch.from_numpy(par_tempX.astype(np.float32)).float())
            adjs.append(get_adj_matrix(par_tempX, topk).to_dense().float())
            if n_feats_flag:
                n_feats.append(len(par_tempX[0]))
        batch_labels = labels[batch_size*batch_num:]
        batch_train_bool, batch_val_bool = generate_permutation(batch_labels, train_ratio)
        batch_labels, batch_train_bool, batch_val_bool = torch.from_numpy(batch_labels), torch.from_numpy(batch_train_bool), torch.from_numpy(batch_val_bool)
        print(f'labels: {batch_labels.shape} train_bool: {batch_train_bool.sum()} val_bool: {batch_val_bool.sum()}')
        batch_list.append([(inputs,adjs),  [(batch_labels, batch_train_bool, batch_val_bool),torch.tensor(0.0,dtype=inputs[0].dtype)]])

    print(f'n_view: {n_view} n_node: {n_node} n_feats: {n_feats} n_class: {n_class}')

    return batch_list, n_view, n_node, n_feats, n_class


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




if __name__ == '__main__':
    adjs, inputs, labels, train_bool, val_bool, n_view, n_node, n_feats, n_class = load_mat('../data/cora-Llama-3.2-1B.mat', topk=10)
    homogeneous_degree(adjs, labels)