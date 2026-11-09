"""把数据划分到客户端的三种方式。

所有函数返回 List[List[int]]：每个子列表是一个客户端拿到的样本下标。
划分只依据每个样本的领域/类别标签（labels），与具体数据集解耦。
"""
import numpy as np


def iid_split(n, n_clients, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    return [part.tolist() for part in np.array_split(idx, n_clients)]


def dirichlet_split(labels, n_clients, alpha, seed=0):
    """按类别做 Dirichlet 非均匀划分（Hsu et al. 2019 的变体）。

    alpha 越小各客户端的类别分布越 skew；alpha -> inf 趋近 iid。
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    client_idx = [[] for _ in range(n_clients)]
    for c in np.unique(labels):
        pool = np.where(labels == c)[0]
        rng.shuffle(pool)
        q = rng.dirichlet([alpha] * n_clients)
        cuts = (np.cumsum(q) * len(pool)).astype(int)[:-1]
        for i, part in enumerate(np.split(pool, cuts)):
            client_idx[i].extend(part.tolist())
    for lst in client_idx:
        rng.shuffle(lst)
    return client_idx


def domain_split(domains, n_clients, seed=0):
    """按领域整体分配，目标是"每个客户端拿到完整的一个或几个领域"。

    - 领域数 >= 客户端数：贪心，把大领域依次分给当前样本量最小的客户端；
    - 领域数 < 客户端数：先每个客户端分一个领域，多余客户端从样本最多的
      领域里均匀分出（该领域被摊到多个客户端，其余领域仍保持完整）。
    """
    rng = np.random.default_rng(seed)
    idx_by_domain = {}
    for i, d in enumerate(domains):
        idx_by_domain.setdefault(d, []).append(i)
    for pool in idx_by_domain.values():
        rng.shuffle(pool)
    groups = [list(v) for v in idx_by_domain.values()]
    groups.sort(key=len, reverse=True)

    client_idx = [[] for _ in range(n_clients)]
    if len(groups) >= n_clients:
        loads = [0] * n_clients
        for g in groups:
            c = min(range(n_clients), key=lambda i: loads[i])
            client_idx[c].extend(g)
            loads[c] += len(g)
    else:
        for c, g in enumerate(groups):
            client_idx[c].extend(g)
        n_extra = n_clients - len(groups)
        biggest = groups[0]
        if len(biggest) < n_extra:
            raise ValueError("客户端数比领域数多太多，最大领域不够分；请减少 n_clients 或改用 dirichlet")
        parts = np.array_split(np.array(biggest), n_extra + 1)
        client_idx[0] = list(parts[0])
        for j, c in enumerate(range(len(groups), n_clients), start=1):
            client_idx[c] = list(parts[j])
    for lst in client_idx:
        rng.shuffle(lst)
    return client_idx
