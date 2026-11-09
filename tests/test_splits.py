import numpy as np

from fedlora.data.splits import dirichlet_split, domain_split, iid_split


def _check_cover_and_disjoint(parts, n):
    flat = [i for p in parts for i in p]
    assert sorted(flat) == list(range(n)), "每个样本必须恰好分给一个客户端"


def test_iid_balanced():
    parts = iid_split(100, 4, seed=0)
    _check_cover_and_disjoint(parts, 100)
    assert all(abs(len(p) - 25) <= 1 for p in parts)


def test_dirichlet_skew_and_cover():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 3, size=600)
    parts = dirichlet_split(labels, 5, alpha=0.1, seed=0)
    _check_cover_and_disjoint(parts, 600)
    sizes = [len(p) for p in parts]
    assert max(sizes) / min(sizes) > 3, "小 alpha 下各客户端样本量应明显不均衡"


def test_dirichlet_large_alpha_near_iid():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, size=1000)
    parts = dirichlet_split(labels, 4, alpha=100.0, seed=1)
    _check_cover_and_disjoint(parts, 1000)
    sizes = [len(p) for p in parts]
    assert max(sizes) / min(sizes) < 1.5, "大 alpha 下应当接近均匀"


def test_domain_split_one_domain_per_client():
    domains = ["a", "b", "c"] * 40
    parts = domain_split(domains, 3, seed=0)
    _check_cover_and_disjoint(parts, 120)
    for p in parts:
        assert len({domains[i] for i in p}) == 1, "每个客户端只应拿到一个完整领域"


def test_domain_split_more_clients_than_domains():
    domains = ["a"] * 50 + ["b"] * 30 + ["c"] * 20
    parts = domain_split(domains, 5, seed=0)
    _check_cover_and_disjoint(parts, 100)
    assert all(len(p) > 0 for p in parts), "划分后不允许出现空客户端"
