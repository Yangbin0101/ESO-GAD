import numpy as np
import scipy.sparse as sp
import random
import scipy.io as sio
import argparse
import pickle as pkl
import networkx as nx
import sys
import os
import os.path as osp
from sklearn import preprocessing
from scipy.spatial.distance import euclidean
import warnings
warnings.filterwarnings("ignore")
def dense_to_sparse(dense_matrix):
    shape = dense_matrix.shape
    row = []
    col = []
    data = []
    for i, r in enumerate(dense_matrix):
        for j in np.where(r > 0)[0]:
            row.append(i)
            col.append(j)
            data.append(dense_matrix[i, j])
    sparse_matrix = sp.coo_matrix((data, (row, col)), shape=shape).tocsc()
    return sparse_matrix

def parse_index_file(filename):
    """Parse index file."""
    index = []
    for line in open(filename):
        index.append(int(line.strip()))
    return index

def load_citation_datadet(dataset_str):
    names = ['x', 'y', 'tx', 'ty', 'allx', 'ally', 'graph']
    objects = []
    for i in range(len(names)):
        with open("raw_dataset/{}/ind.{}.{}".format(dataset_str, dataset_str, names[i]), 'rb') as f:
            if sys.version_info > (3, 0):
                objects.append(pkl.load(f, encoding='latin1'))
            else:
                objects.append(pkl.load(f))
    x, y, tx, ty, allx, ally, graph = tuple(objects)
    test_idx_reorder = parse_index_file("raw_dataset/{}/ind.{}.test.index".format(dataset_str, dataset_str))
    test_idx_range = np.sort(test_idx_reorder)
    features = sp.vstack((allx, tx)).tolil()
    features[test_idx_reorder, :] = features[test_idx_range, :]
    adj = nx.adjacency_matrix(nx.from_dict_of_lists(graph))
    labels = np.vstack((ally, ty))
    labels[test_idx_reorder, :] = labels[test_idx_range, :]
    adj_dense = np.array(adj.todense(), dtype=np.float64)
    attribute_dense = np.array(features.todense(), dtype=np.float64)
    cat_labels = np.array(np.argmax(labels, axis=1).reshape(-1, 1), dtype=np.uint8)
    return attribute_dense, adj_dense, cat_labels


parser = argparse.ArgumentParser()

parser.add_argument("--dataset", type=str, default="cora")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--clique_size", type=int, default=5)
parser.add_argument("--k", type=int, default=50)
# 异常比例：0.05 / 0.02 / 0.01 / 0.005
parser.add_argument("--anomaly_ratio", type=float, default=0.005)
args = parser.parse_args()
AD_dataset_list = ["BlogCatalog", "Flickr"]
Citation_dataset_list = ["cora", "pubmed"]


def balanced_clique_sizes(structure_num, target_size=5):
    num_groups = max(1, (structure_num + target_size // 2) // target_size)
    num_groups = min(num_groups, structure_num // 2)
    base_size = structure_num // num_groups
    remainder = structure_num % num_groups
    group_sizes = [base_size + (1 if i < remainder else 0) for i in range(num_groups)]
    return group_sizes
def inject_structural_anomalies(adj_dense, structure_anomaly_idx, target_size=5, max_attempts=1000):
    structure_num = len(structure_anomaly_idx)
    if structure_num == 0:
        return adj_dense, [], 0
    group_sizes = balanced_clique_sizes(structure_num, target_size)
    original_adj = adj_dense.copy()
    groups = None
    for attempt in range(max_attempts):
        shuffled = structure_anomaly_idx.copy()
        random.shuffle(shuffled)
        candidate_groups = []
        start = 0
        valid = True

        for size in group_sizes:
            group = shuffled[start:start + size]
            start += size
            sub_adj = original_adj[np.ix_(group, group)].copy()
            np.fill_diagonal(sub_adj, 1)
            missing_edges = (sub_adj <= 0)
            added_degree = missing_edges.sum(axis=1)
            if np.any(added_degree == 0):
                valid = False
                break
            candidate_groups.append(group)
        if valid:
            groups = candidate_groups
            break
    for group in groups:
        adj_dense[np.ix_(group, group)] = 1.0
        adj_dense[group, group] = 0.0
    before = np.triu(original_adj > 0, k=1)
    after = np.triu(adj_dense > 0, k=1)
    num_added_edges = int(np.count_nonzero(after & ~before))
    print("Structural anomaly groups:", len(groups))
    print("Clique sizes:", [len(g) for g in groups])
    print("New undirected edges:", num_added_edges)
    return adj_dense, groups, num_added_edges
def inject_contextual_anomalies(attribute_dense, attribute_anomaly_idx, k=50):
    original_features = attribute_dense.copy()
    num_nodes = original_features.shape[0]
    k = min(k, num_nodes - 1)
    feature_distances = []
    for i in attribute_anomaly_idx:
        candidates = random.sample([j for j in range(num_nodes) if j != i], k)
        candidate_features = original_features[candidates]
        distances = np.linalg.norm(candidate_features - original_features[i], axis=1)
        max_pos = int(np.argmax(distances))
        max_idx = candidates[max_pos]
        max_dist = float(distances[max_pos])
        attribute_dense[i] = original_features[max_idx]
        feature_distances.append(max_dist)
    print("Contextual anomalies:", len(attribute_anomaly_idx))
    if feature_distances:
        print("Mean attribute distance:", round(float(np.mean(feature_distances)), 4))
    return attribute_dense


if __name__ == "__main__":
    dataset_str = args.dataset
    seed = args.seed
    np.random.seed(seed)
    random.seed(seed)
    print("=" * 60)
    print("Dataset:", dataset_str)
    print("Seed:", seed)
    print("Anomaly ratio:", args.anomaly_ratio)
    print("Target clique size:", args.clique_size)
    print("=" * 60)
    if dataset_str in AD_dataset_list:
        data = sio.loadmat(f"./raw_dataset/{dataset_str}/{dataset_str}.mat")
        attribute_dense = np.array(data["Attributes"].todense())
        attribute_dense = preprocessing.normalize(attribute_dense, axis=0)
        adj_dense = np.array(data["Network"].todense())
        cat_labels = data["Label"]
    elif dataset_str in Citation_dataset_list:
        attribute_dense, adj_dense, cat_labels = load_citation_datadet(dataset_str)
    num_node = adj_dense.shape[0]
    all_idx = list(range(num_node))
    random.shuffle(all_idx)
    anomaly_num = int(num_node * args.anomaly_ratio)
    anomaly_idx = all_idx[:anomaly_num]
    structure_num = anomaly_num // 2
    structure_anomaly_idx = anomaly_idx[:structure_num]
    attribute_anomaly_idx = anomaly_idx[structure_num:]
    print("Total nodes:", num_node)
    print("Total anomalies:", anomaly_num)
    print("Structural anomalies:", len(structure_anomaly_idx))
    print("Contextual anomalies:", len(attribute_anomaly_idx))
    label = np.zeros((num_node, 1), dtype=np.uint8)
    label[anomaly_idx, 0] = 1
    str_anomaly_label = np.zeros((num_node, 1), dtype=np.uint8)
    str_anomaly_label[structure_anomaly_idx, 0] = 1
    attr_anomaly_label = np.zeros((num_node, 1), dtype=np.uint8)
    attr_anomaly_label[attribute_anomaly_idx, 0] = 1
    print("\nConstructing structural anomalies...")
    adj_dense, groups, num_added_edges = inject_structural_anomalies(adj_dense, structure_anomaly_idx, target_size=args.clique_size)
    print("\nConstructing contextual anomalies...")
    attribute_dense = inject_contextual_anomalies(attribute_dense, attribute_anomaly_idx, k=args.k)
    attribute = dense_to_sparse(attribute_dense)
    adj = dense_to_sparse(adj_dense)
    os.makedirs("dataset_new", exist_ok=True)
    save_path = f"dataset_new/{dataset_str}_ratio_{args.anomaly_ratio}.mat"
    sio.savemat(save_path, {"Network": adj, "Attributes": attribute, "Label": label, "Class": cat_labels, "str_anomaly_label": str_anomaly_label, "attr_anomaly_label": attr_anomaly_label, "anomaly_ratio": args.anomaly_ratio, "actual_anomaly_ratio": anomaly_num / num_node, "anomaly_num": anomaly_num, "normal_num": num_node - anomaly_num, "target_clique_size": args.clique_size, "clique_sizes": np.array([len(g) for g in groups], dtype=np.int32), "num_added_edges": num_added_edges, "seed": seed})
    print("\nDataset construction completed!")
    print("Saved to:", save_path)