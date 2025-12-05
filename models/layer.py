import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import RelaxedBernoulli
import math
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture


def build_symmetric_matrix(mt_tensor):
    return mt_tensor + \
           mt_tensor.T * (mt_tensor.T > mt_tensor).float() \
           - mt_tensor * (mt_tensor.T > mt_tensor).float()


def normalize_adj(adj, top_k=10, equal=True):
    # topk
    if top_k is not None:
        topk_ind = torch.argsort(adj, -1, descending=True)[:, :top_k]  # [n, topk]
        topk_minus_ind = torch.argsort(adj, -1, descending=True)[:, top_k:]  # [n, n-topk]
        adj.scatter_(-1, topk_ind, 1.)
        adj.scatter_(-1, topk_minus_ind, 0.)

    if equal:
        # symmetric
        adj = build_symmetric_matrix(adj)

        # add Identity
        adj = adj + torch.eye(adj.size(0), dtype=adj.dtype, device=adj.device)

    # norm
    row_sum = adj.sum(-1)
    r_inv = torch.pow(row_sum, -1)
    r_inv = torch.where(r_inv == torch.inf, 0., r_inv)
    adj = torch.diag(r_inv) @ adj
    return adj


def get_adj_initial(x, top_k):
    adj = x @ x.T # [n,n]
    adj = normalize_adj(adj, top_k)
    return adj


class SingleViewParaPar(nn.Module):
    def __init__(self, max_cluster, in_f, min_cluster=2, gamma=0.05, save=False):
        super().__init__()
        self.max_cluster = max_cluster
        self.in_f = in_f
        self.min_cluster = min_cluster
        self.gamma = gamma
        self.save = save
        self.anchors = nn.Parameter(torch.FloatTensor(max_cluster, in_f), True)
        self.reset_parameters()

    def reset_parameters(self):
        std = 1. / math.sqrt(self.in_f)
        self.anchors.data.uniform_(-std, std)

    def forward(self, x):
        # x [n,in_f]
        dtype, device = x.dtype, x.device
        if self.max_cluster == 1:
            x_list = [x,]
            S_pa = torch.ones([x.size(0), 1], dtype=dtype, device=device)
            reg_loss = torch.tensor(0., dtype=dtype, device=device)
            return x_list, S_pa, reg_loss

        S_I = x @ self.anchors.T # [n,max_cluster]
        S_best, S_score_best  = None, torch.tensor(0., dtype=dtype, device=device)
        E1_reg_loss = torch.tensor(0., dtype=dtype, device=device)
        for n_cluster in range(self.min_cluster, self.max_cluster + 1):
            S_n_cluster_o = S_I[:, :n_cluster] # [n, n_cluster]
            S_n_cluster = F.softmax(S_n_cluster_o, dim=-1) # [n, n_cluster]
            score_matrix = S_n_cluster.T @ S_n_cluster # [n_cluster, n_cluster]
            digs = torch.trace(score_matrix)/ torch.tensor(n_cluster, dtype=dtype, device=device)
            r_digs = (score_matrix.sum()-torch.trace(score_matrix))/(torch.tensor(n_cluster**2-n_cluster, dtype=dtype, device=device))
            E1_reg_loss = E1_reg_loss + r_digs/(digs + 1e-6)
            cur_S_score = digs/(r_digs * torch.tensor(n_cluster**self.gamma, dtype=dtype, device=device) + 1e-6)
            if cur_S_score > S_score_best:
                S_score_best = cur_S_score
                S_best = S_n_cluster_o

        # partition
        S = S_best
        n_cluster = S_best.size(-1)
        S_sf = F.softmax(S, dim=-1) # [n, n_cluster]
        #print(F.one_hot(torch.argmax(S_sf, dim=-1)).sum(0))
        S_pa = F.gumbel_softmax(S, 0.1, hard=True, dim=-1)
        if self.save:
            torch.save(S_pa, 'S_pa.pth')

        x_list = []
        for i in range(n_cluster):
            idx = S_pa[:, i]
            idx = idx.bool()
            if idx.sum() < 1:
                x_list.append(None)
                continue
            x_list.append(x[idx, :])

        # regularization
        score_anchors = self.anchors @ self.anchors.T # [max_cluster, max_cluster]
        anchors_digs = torch.trace(score_anchors)/torch.tensor(self.max_cluster, dtype=dtype, device=device)
        anchors_r_digs = (score_anchors.sum()-torch.trace(score_anchors))/(torch.tensor(self.max_cluster**2-self.max_cluster, dtype=dtype, device=device))
        E2_reg_loss = anchors_r_digs/(anchors_digs + 1e-6)

        return x_list, S_pa,  E1_reg_loss + E2_reg_loss


class RandomPar(nn.Module):
    def __init__(self, n_cluster, save=False):
        super().__init__()
        self.n_cluster = n_cluster # small
        self.save = save

    def forward(self, x):
        # x [n, d]
        if self.n_cluster == 1:
            return [x,], torch.ones([x.size(0),1], dtype=x.dtype, device=x.device)

        clu_ind = torch.randint(0, self.n_cluster, [x.size(0),]) # [n,]
        S = F.one_hot(clu_ind, self.n_cluster) # [n, n_cluster]
        S = S.float().to(x.device)
        if self.save:
            torch.save(S, 'r_S_pa.pth')

        x_list = []
        for i in range(self.n_cluster):
            idx = S[:,i]
            idx = idx.bool()
            if idx.sum() < 1:
                x_list.append(None)
                continue
            x_list.append(x[idx,:])

        reg_loss = torch.tensor(0., dtype=x.dtype, device=x.device)
        return x_list, S, reg_loss


class KMeansPar(nn.Module):
    def __init__(self, n_cluster, save=False):
        super().__init__()
        self.n_cluster = n_cluster
        self.save = save

        self.S = None

    def forward(self, x):
        if self.n_cluster == 1:
            return [x,], torch.ones([x.size(0),1], dtype=x.dtype, device=x.device)

        if self.S == None:
            clu_ind = torch.tensor(KMeans(n_clusters=self.n_cluster).fit_predict(x.detach().cpu().numpy()), dtype=torch.int64, device=x.device)
            S = F.one_hot(clu_ind, self.n_cluster)  # [n, n_cluster]
            S = S.float().to(x.device)
            self.S = S
        else:
            S = self.S
        if self.save:
            torch.save(S, 'k_S_pa.pth')

        x_list = []
        for i in range(self.n_cluster):
            idx = S[:, i]
            idx = idx.bool()
            if idx.sum() < 1:
                x_list.append(None)
                continue
            x_list.append(x[idx, :])

        reg_loss = torch.tensor(0., dtype=x.dtype, device=x.device)
        return x_list, S, reg_loss


class GaussianPar(nn.Module):
    def __init__(self, n_cluster, save=False):
        super().__init__()
        self.n_cluster = n_cluster
        self.save = save

        self.S = None

    def forward(self, x):
        if self.n_cluster == 1:
            return [x,], torch.ones([x.size(0),1], dtype=x.dtype, device=x.device)

        if self.S == None:
            clu_ind = torch.tensor(GaussianMixture(n_components=self.n_cluster).fit_predict(x.to(torch.float64).detach().cpu().numpy()), dtype=torch.int64, device=x.device)
            S = F.one_hot(clu_ind, self.n_cluster)  # [n, n_cluster]
            S = S.float().to(x.device)
            self.S = S
        else:
            S = self.S
        if self.save:
            torch.save(S, 'k_S_pa.pth')

        x_list = []
        for i in range(self.n_cluster):
            idx = S[:, i]
            idx = idx.bool()
            if idx.sum() < 1:
                x_list.append(None)
                continue
            x_list.append(x[idx, :])

        reg_loss = torch.tensor(0., dtype=x.dtype, device=x.device)
        return x_list, S, reg_loss


class SingleViewRev(nn.Module):
    def forward(self, x_list, S):
        if len(x_list) == 1:
            return x_list[0]

        for x_t in x_list:
            if x_t is not None:
                d = x_t.size(-1)
                break
        n = S.size(0)
        n_cluster = S.size(-1)

        x = torch.zeros([n, d], dtype=S.dtype, device=S.device)
        for i in range(n_cluster):
            idx = S[:, i]
            idx = idx.bool()
            if idx.sum() < 1:
                continue
            x[idx, :] = x_list[i]
        return x


class GraphConvLayer(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.in_f = in_f
        self.out_f = out_f
        self.weight = nn.Parameter(torch.FloatTensor(in_f, out_f), True)
        self.bias = nn.Parameter(torch.FloatTensor(out_f), True)
        self.reset_parameters()

    def reset_parameters(self):
        std = 1. / math.sqrt(self.weight.size(-1))
        self.weight.data.uniform_(-std, std)
        self.bias.data.uniform_(-std, std)

    def forward(self, x, adj, beta=1.0):
        x = torch.mm(adj, x) # [n, d]
        if self.in_f != self.out_f:
            W = self.weight
        else:
            W = (1 - beta) * torch.eye(self.out_f, device=x.device, dtype=x.dtype) + beta * self.weight
        x = x @ W
        x = x + self.bias
        return x


class GraphStructureLayer(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_f, out_f), True)
        self.reset_parameters()

    def reset_parameters(self):
        std = 1. / math.sqrt(self.weight.size(-1))
        self.weight.data.uniform_(-std, std)

    def forward(self, x, adj, top_k=10):
        # x [n, d]
        # adj [n, n]
        # compute BC
        BC_matrix = torch.sqrt(adj) @ torch.sqrt(adj.T) # [n,n]
        BC_matrix = x @ self.weight @ self.weight.T @ x.T + BC_matrix

        adj_new = normalize_adj(BC_matrix, top_k)
        adj = adj + adj_new
        adj = normalize_adj(adj, top_k)

        return adj


class GraphConvStructureLayer(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.in_f = in_f
        self.out_f = out_f

        self.gc = GraphConvLayer(in_f, out_f)
        self.gsl = GraphStructureLayer(in_f, in_f//2)

    def forward(self, x, adj=None, top_k=10):
        if adj is None:
            adj = get_adj_initial(x, top_k)
        else:
            adj = self.gsl(x, adj, top_k)
            #pass # sub-model2
        L = torch.eye(adj.size(0), device=adj.device, dtype=adj.dtype) - adj

        x = self.gc(x, adj)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        reg_loss = torch.trace(x.T @ L @ x)
        return x, adj, reg_loss