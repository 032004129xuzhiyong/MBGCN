from models.layer import *
import math
import torch
import torch.nn as nn
import torch.nn.functional as F



class MBGCN(nn.Module):
    def __init__(self, n_feats, n_class,
                 max_cluster, n_layer, hid_dim, top_k,
                 alpha=0.1, beta=0.1, gamma=0.05, min_cluster=2):
        super().__init__()
        self.n_feats = n_feats
        self.n_class = n_class
        self.max_cluster = max_cluster
        self.n_layer = n_layer
        self.hid_dim = hid_dim
        self.top_k = top_k
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.min_cluster = min_cluster
        self.n_view = len(n_feats)

        # Partition Layers
        self.ViewParModule = nn.ModuleList([
            SingleViewParaPar(max_cluster, n_feats[v], min_cluster, gamma) for v in range(self.n_view)
            #RandomPar(max_cluster) for _ in range(self.n_view) #sub-model1
            #KMeansPar(max_cluster) for _ in range(self.n_view)
            #GaussianPar(max_cluster) for _ in range(self.n_view)
        ])

        # Conv Structure Layers
        self.LViewModule = nn.ModuleList()
        for li in range(self.n_layer):
            self.LViewModule.append(nn.ModuleList())
            for v in range(self.n_view):
                if li == 0:
                    self.LViewModule[-1].append(GraphConvStructureLayer(n_feats[v], hid_dim))
                else:
                    self.LViewModule[-1].append(GraphConvStructureLayer(hid_dim, hid_dim))

        # # sub-model2
        # self.LViewModule = nn.ModuleList()
        # for li in range(self.n_layer):
        #     self.LViewModule.append(nn.ModuleList())
        #     for v in range(self.n_view):
        #         self.LViewModule[-1].append(nn.ModuleList())
        #         for pi in range(self.max_cluster):
        #             if li == 0:
        #                 self.LViewModule[-1][-1].append(GraphConvStructureLayer(n_feats[v], hid_dim))
        #             else:
        #                 self.LViewModule[-1][-1].append(GraphConvStructureLayer(hid_dim, hid_dim))


        # Rev
        self.rev = SingleViewRev()
        # Local
        self.L_View = nn.Parameter(torch.FloatTensor(self.n_view), True)
        # Global
        self.g_linear = nn.Sequential(
            nn.Linear(sum(n_feats), hid_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hid_dim, hid_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
        )

        # Out
        self.out = nn.Linear(hid_dim, n_class)

        self.reset_parameters()

    def reset_parameters(self):
        self.L_View.data.fill_(1. / self.n_view)

    def forward(self, v_list_and_adj_list):
        v_list, adj_list = v_list_and_adj_list
        del adj_list

        total_reg_loss = torch.tensor(0.0, dtype=v_list[0].dtype, device=v_list[0].device)

        # partition
        each_view_x_list, each_view_S_pa = [], []
        for i in range(self.n_view):
            x_list, S_pa, reg_loss = self.ViewParModule[i](v_list[i])
            each_view_x_list.append(x_list)
            each_view_S_pa.append(S_pa)
        # set initial adj_list for each view
        each_view_adj_list = []
        skip_x = []
        for i in range(self.n_view):
            cur_view_length = len(each_view_x_list[i])
            each_view_adj_list.append([None for _ in range(cur_view_length)])
            skip_x.append([None for _ in range(cur_view_length)])

        # each layer, each view
        for li in range(self.n_layer):
            ViewModules = self.LViewModule[li]
            for v in range(self.n_view):
                curViewModule = ViewModules[v]
                cur_view_par_S_pa = each_view_S_pa[v]
                real_cluster = cur_view_par_S_pa.size(-1)
                for pi in range(real_cluster):
                    x_pi = each_view_x_list[v][pi]
                    adj_pi = each_view_adj_list[v][pi]

                    if x_pi is not None:
                        out_x_pi, out_adj_pi, reg_loss = curViewModule(x_pi, adj_pi, self.top_k)
                        if li == 0:
                            skip_x[v][pi] = out_x_pi
                        else:
                            out_x_pi = out_x_pi * (1-self.beta) + self.beta * skip_x[v][pi]
                        # update x_pi, adj_pi for next layer
                        each_view_x_list[v][pi] = out_x_pi
                        each_view_adj_list[v][pi] = out_adj_pi

                    # x_pi_layer = curViewModule[pi] #sub-model2
                    # if x_pi is not None:
                    #     out_x_pi, out_adj_pi, reg_loss = x_pi_layer(x_pi, adj_pi, self.top_k)
                    #     each_view_x_list[v][pi] = out_x_pi
                    #     each_view_adj_list[v][pi] = out_adj_pi

            # cur layer, all views and partitions
            # each view combines with next view
            # preserve first view x_list
            # sub-model3
            first_x_list = each_view_x_list[0]
            for v in range(self.n_view):
                cur_v_x_list = each_view_x_list[v]
                cur_v_S_pa = each_view_S_pa[v]
                next_v_x_list = first_x_list if v == self.n_view - 1 else each_view_x_list[v + 1]
                next_v_S_pa = each_view_S_pa[0] if v == self.n_view - 1 else each_view_S_pa[v + 1]
                # cur view, each partition fuse best partition for next view
                # continue if cur view cur partition is None
                two_views_S_score = cur_v_S_pa.T @ next_v_S_pa # [cur_clu, next_clu]
                # min/max distance for each partition, cur view
                cur_v_real_clu = cur_v_S_pa.size(-1)
                next_v_real_clu = next_v_S_pa.size(-1)
                for pi in range(cur_v_real_clu):
                    cur_pi_score_with_next_pis = two_views_S_score[pi]
                    next_pi_best = None
                    cur_pi_x = cur_v_x_list[pi]  # [n1,d]
                    if torch.sum(cur_pi_score_with_next_pis) > 0.:
                        next_pi_best = torch.argmax(cur_pi_score_with_next_pis)
                        next_pi_x = next_v_x_list[next_pi_best] # [n2,d]
                        # cur partition near next best partition
                        total_reg_loss += torch.cdist(cur_pi_x, next_pi_x).mean() * (1./math.exp(self.n_layer-(li+1)))

            # for comparison experiment
            # over-smoothing
            # for v in range(self.n_view):
            #     cur_v_x_list = each_view_x_list[v]
            #     #first_x = cur_v_x_list[0]
            #     cur_v_S_pa = each_view_S_pa[v]
            #     cur_v_real_clu = cur_v_S_pa.size(-1)
            #     for pi in range(cur_v_real_clu):
            #         cur_pi_x = cur_v_x_list[pi]  # [n1,d]
            #         next_pi_idx = pi + 1 if pi < cur_v_real_clu - 1 else 0
            #         next_pi_x =cur_v_x_list[next_pi_idx] # [n2,d]
            #         P12 = normalize_adj(cur_pi_x@next_pi_x.T, self.top_k, False)
            #         P21 = P12.T
            #         each_view_x_list[v][pi] = cur_pi_x + P12@next_pi_x
            #         each_view_x_list[v][next_pi_idx] = next_pi_x + P21@cur_pi_x

        # local
        h_s_list = []
        for i in range(self.n_view):
            cur_v_x_list = each_view_x_list[i]
            cur_v_S_pa = each_view_S_pa[i]
            rev_x = self.rev(cur_v_x_list, cur_v_S_pa)
            h_s_list.append(rev_x)
        h_s = torch.stack(h_s_list)
        h_s = (h_s * self.L_View.unsqueeze(-1).unsqueeze(-1)).sum(dim=0)

        # global sub-model3
        h_g = torch.concat(v_list, dim=-1)
        h_g = self.g_linear(h_g)
        h_s = h_s * (1-self.alpha) + self.alpha * h_g

        h_s = self.out(h_s)
        return h_s, total_reg_loss