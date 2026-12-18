import dgl
import pandas as pd
from rdkit.Chem import MolFromSmiles
import numpy as np
from dgl.data.graph_serialize import save_graphs, load_graphs
import torch as th
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold, rdScaffoldNetwork
from rdkit.Chem import BRICS, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
import json
import hashlib
from tqdm.auto import tqdm


# 核心数据构建模块，将SMILES转为DGL图，生成节点/边特征

# ================= BRICS改进分片算法 =================


def brics_heavy_count(mol, atom_ids):
    """计算片段中的重原子数"""
    return sum(1 for i in atom_ids if mol.GetAtomWithIdx(i).GetAtomicNum() > 1)


def brics_fragment_components_after_cut(mol, bond_ids):
    """在给定 bond_ids 上断键，返回每个fragment的atom id list"""
    if not bond_ids:
        return mol, [list(range(mol.GetNumAtoms()))]
    fm = Chem.FragmentOnBonds(mol, bond_ids, addDummies=False)
    frags = Chem.GetMolFrags(fm, asMols=False, sanitizeFrags=False)
    return fm, [list(f) for f in frags]


def brics_build_frag_adjacency(mol, frags, cut_bond_pairs):
    """根据被切断的键，构建 fragment 间邻接关系"""
    atom_to_fid = {}
    for fid, atoms in enumerate(frags):
        for a in atoms:
            atom_to_fid[a] = fid

    adj = {i: set() for i in range(len(frags))}
    cut_edges = []
    for a, b, bondIdx in cut_bond_pairs:
        f1, f2 = atom_to_fid.get(a), atom_to_fid.get(b)
        if f1 is not None and f2 is not None and f1 != f2:
            adj[f1].add(f2)
            adj[f2].add(f1)
            cut_edges.append((f1, f2, bondIdx))
    return atom_to_fid, adj, cut_edges


def brics_fragments_no_tiny(smiles, min_heavy_atoms=2):
    """
    改进的BRICS分片：避免过小片段
    - 先按BRICS规则找可断键并断开
    - 如果产生小于阈值的碎片，就合并回相邻大碎片

    Args:
        smiles: 分子SMILES
        min_heavy_atoms: 最小重原子数阈值，默认2（去除单原子片段）

    Returns:
        final_frags: 片段原子索引列表
        frag_smiles: 片段SMILES列表
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [], []

    # 1) 找 BRICS 可断键
    try:
        brics_bonds = list(BRICS.FindBRICSBonds(mol))
    except Exception:
        return [list(range(mol.GetNumAtoms()))], [smiles]

    if not brics_bonds:
        # 没有可断键，返回整个分子
        return [list(range(mol.GetNumAtoms()))], [smiles]

    # 转成 bondIdx 列表
    cut_bond_pairs = []
    cut_bond_ids = []
    for (a, b), (_t1, _t2) in brics_bonds:
        bond = mol.GetBondBetweenAtoms(int(a), int(b))
        if bond is None:
            continue
        cut_bond_pairs.append((int(a), int(b), bond.GetIdx()))
        cut_bond_ids.append(bond.GetIdx())

    if not cut_bond_ids:
        return [list(range(mol.GetNumAtoms()))], [smiles]

    # 2) 先全部切开
    active_cut_bonds = set(cut_bond_ids)

    # 3) 如果有过小片段：撤销一些 cut bonds 来合并
    max_iterations = 100  # 防止无限循环
    iteration = 0

    while iteration < max_iterations:
        iteration += 1
        _, frags = brics_fragment_components_after_cut(mol, sorted(active_cut_bonds))

        # 找所有小片段
        small_fids = []
        for fid, atoms in enumerate(frags):
            if brics_heavy_count(mol, atoms) < min_heavy_atoms:
                small_fids.append(fid)

        if not small_fids:
            break  # 没有小片段了

        # 构建邻接关系
        cur_cut_pairs = []
        for a, b, bondIdx in cut_bond_pairs:
            if bondIdx in active_cut_bonds:
                cur_cut_pairs.append((a, b, bondIdx))

        atom_to_fid, adj, cut_edges = brics_build_frag_adjacency(mol, frags, cur_cut_pairs)

        # 选一个最小碎片处理
        sf = small_fids[0]
        if not adj[sf]:
            break  # 没邻居，无法合并

        # 找"最大的邻居"并回去
        neighbor_sizes = []
        for nb in adj[sf]:
            neighbor_sizes.append((brics_heavy_count(mol, frags[nb]), nb))
        neighbor_sizes.sort(reverse=True)
        best_nb = neighbor_sizes[0][1]

        # 撤销连接 sf 和 best_nb 的某条 cut bond
        removed = False
        for f1, f2, bondIdx in cut_edges:
            if (f1 == sf and f2 == best_nb) or (f2 == sf and f1 == best_nb):
                active_cut_bonds.discard(bondIdx)
                removed = True
                break

        if not removed:
            break

    # 4) 最终片段
    _, final_frags = brics_fragment_components_after_cut(mol, sorted(active_cut_bonds))

    # 生成片段SMILES
    frag_smiles = []
    for atoms in final_frags:
        try:
            fs = Chem.MolFragmentToSmiles(
                mol,
                atomsToUse=sorted(atoms),
                canonical=True,
                isomericSmiles=False,
                kekuleSmiles=True,
            )
            frag_smiles.append(fs)
        except Exception:
            frag_smiles.append("")

    return final_frags, frag_smiles


def get_fragment_smiles_from_mol(mol, atom_indices):
    """
    从 RDKit Mol + 原子索引集合生成片段 SMILES
    使用 RDKit 内置的 MolFragmentToSmiles，正确处理芳香性/键型
    """
    if mol is None or not atom_indices:
        return None
    atom_list = sorted(set(atom_indices))

    try:
        # kekuleSmiles=True：输出用单双键表示，避免芳香导致的 sanitize/kekulize 异常
        return Chem.MolFragmentToSmiles(
            mol,
            atomsToUse=atom_list,
            canonical=True,
            isomericSmiles=False,
            kekuleSmiles=True,
        )
    except Exception:
        # 兜底：不 kekule，也许还能出（可能会带小写芳香）
        try:
            return Chem.MolFragmentToSmiles(
                mol,
                atomsToUse=atom_list,
                canonical=True,
                isomericSmiles=False,
                kekuleSmiles=False,
            )
        except Exception:
            return None


def count_heavy_atoms(mol, atom_indices):
    """计算片段中的重原子数（非氢原子）"""
    count = 0
    for idx in atom_indices:
        if mol.GetAtomWithIdx(idx).GetAtomicNum() > 1:
            count += 1
    return count


def get_ring_atoms(mol):
    """获取分子中所有环的原子索引"""
    ring_info = mol.GetRingInfo()
    rings = []
    for ring in ring_info.AtomRings():
        rings.append(set(ring))
    return rings


def complete_rings(mol, atom_indices):
    """
    环完整性约束：如果片段包含某个环的部分原子，则补全整个环
    """
    atom_set = set(atom_indices)
    rings = get_ring_atoms(mol)

    # 迭代补全，直到没有新原子加入
    changed = True
    while changed:
        changed = False
        for ring in rings:
            # 如果片段包含环的部分原子（但不是全部）
            overlap = atom_set & ring
            if overlap and overlap != ring:
                # 补全整个环
                atom_set = atom_set | ring
                changed = True

    return sorted(list(atom_set))


# read FunctionGroup information
# with open(fName) as f:
#     file = f.read()

# ================= 新FG方案：Ertl/IFG规则 + 环境扩展 =================
# 基于Ertl(2017)的IFG算法：规则驱动的官能团识别，不依赖预定义列表
# 目标：片段重原子数5-12，包含官能团核心+邻域环境

# 杂原子定义
HETEROATOMS = {7, 8, 9, 15, 16, 17, 35, 53}  # N, O, F, P, S, Cl, Br, I


def identify_ifg_cores(mol):
    """
    使用Ertl/IFG规则识别官能团核心

    规则：
    1. 标记所有杂原子(N,O,S,P,卤素)
    2. 标记特殊碳：羰基碳、腈碳、与杂原子多键连接的碳、缩醛碳等
    3. 按连通性合并成官能团核心

    返回: list of atom index sets，每个set是一个官能团核心
    """
    if mol is None:
        return []

    num_atoms = mol.GetNumAtoms()
    marked = [False] * num_atoms

    # Step 1: 标记所有杂原子
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        atomic_num = atom.GetAtomicNum()

        # 杂原子：N, O, S, P, 卤素
        if atomic_num in HETEROATOMS:
            marked[idx] = True

    # Step 2: 标记特殊碳
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        atomic_num = atom.GetAtomicNum()

        # 只处理碳原子
        if atomic_num != 6:
            continue

        # 检查是否需要标记这个碳
        should_mark = False

        for bond in atom.GetBonds():
            neighbor = bond.GetOtherAtom(atom)
            neighbor_num = neighbor.GetAtomicNum()
            bond_type = bond.GetBondType()

            # 规则2a: 羰基碳 (C=O, C=S, C=N)
            if bond_type == Chem.BondType.DOUBLE:
                if neighbor_num in {7, 8, 16}:  # N, O, S
                    should_mark = True
                    break

            # 规则2b: 腈碳 (C≡N)
            if bond_type == Chem.BondType.TRIPLE:
                if neighbor_num == 7:  # N
                    should_mark = True
                    break

            # 规则2c: 与杂原子相连且该碳有多键
            if neighbor_num in HETEROATOMS:
                # 检查这个碳是否有其他多键
                for other_bond in atom.GetBonds():
                    if other_bond.GetIdx() != bond.GetIdx():
                        if other_bond.GetBondType() in {
                            Chem.BondType.DOUBLE,
                            Chem.BondType.TRIPLE,
                        }:
                            should_mark = True
                            break

        # 规则2d: 缩醛/缩酮碳 - 连接两个或更多杂原子的碳
        hetero_neighbors = 0
        for neighbor in atom.GetNeighbors():
            if neighbor.GetAtomicNum() in HETEROATOMS:
                hetero_neighbors += 1
        if hetero_neighbors >= 2:
            should_mark = True

        if should_mark:
            marked[idx] = True

    # Step 3: 按连通性合并marked原子
    # 使用Union-Find或BFS找连通分量
    visited = [False] * num_atoms
    fg_cores = []

    for start_idx in range(num_atoms):
        if not marked[start_idx] or visited[start_idx]:
            continue

        # BFS找连通的marked原子
        core = set()
        queue = [start_idx]
        visited[start_idx] = True

        while queue:
            curr_idx = queue.pop(0)
            core.add(curr_idx)

            atom = mol.GetAtomWithIdx(curr_idx)
            for neighbor in atom.GetNeighbors():
                neighbor_idx = neighbor.GetIdx()
                if marked[neighbor_idx] and not visited[neighbor_idx]:
                    visited[neighbor_idx] = True
                    queue.append(neighbor_idx)

        if len(core) > 0:
            fg_cores.append(core)

    return fg_cores


def get_neighbors_at_hop(mol, atom_indices, hop=1):
    """获取指定原子集合的n-hop邻居"""
    current = set(atom_indices)
    for _ in range(hop):
        new_neighbors = set()
        for idx in current:
            atom = mol.GetAtomWithIdx(idx)
            for neighbor in atom.GetNeighbors():
                new_neighbors.add(neighbor.GetIdx())
        current = current.union(new_neighbors)
    return list(current)


def count_heavy_atoms_in_set(mol, atom_indices):
    """计算原子集合中的重原子数"""
    count = 0
    for idx in atom_indices:
        if mol.GetAtomWithIdx(idx).GetAtomicNum() > 1:
            count += 1
    return count


def get_attachment_atoms(mol, core_indices):
    """获取核心原子的attachment atoms（与核心外相连的邻居）"""
    core_set = set(core_indices)
    attachment = set()
    for idx in core_indices:
        atom = mol.GetAtomWithIdx(idx)
        for neighbor in atom.GetNeighbors():
            neighbor_idx = neighbor.GetIdx()
            if neighbor_idx not in core_set:
                attachment.add(neighbor_idx)
    return list(attachment)


def expand_fg_with_environment(mol, core_indices, min_heavy=2, max_heavy=12):
    """
    扩展官能团核心到合适大小的片段
    规则：默认1-hop；太小补2-hop；太大回退1-hop或只保留核心+attachment
    """
    core_set = set(core_indices)

    # Step 2.1: 1-hop扩展
    s1 = get_neighbors_at_hop(mol, core_indices, hop=1)
    h1 = count_heavy_atoms_in_set(mol, s1)

    # Step 2.2: 如果太小，补2-hop
    if h1 < min_heavy:
        s2 = get_neighbors_at_hop(mol, core_indices, hop=2)
        h2 = count_heavy_atoms_in_set(mol, s2)
        if h2 <= max_heavy:
            return sorted(s2)
        else:
            # 2-hop太大，回退到1-hop
            if h1 <= max_heavy:
                return sorted(s1)

    # Step 2.3: 1-hop在范围内
    if min_heavy <= h1 <= max_heavy:
        return sorted(s1)

    # Step 3: 兜底裁剪 - 1-hop仍然太大
    if h1 > max_heavy:
        # 只保留核心 + attachment atoms
        attachment = get_attachment_atoms(mol, core_indices)
        s_final = list(core_set.union(set(attachment)))
        h_final = count_heavy_atoms_in_set(mol, s_final)
        if h_final >= min_heavy:
            return sorted(s_final)
        # 如果还是太小，返回1-hop
        return sorted(s1)

    # 默认返回1-hop
    return sorted(s1)


def calculate_jaccard_overlap(set1, set2):
    """计算两个集合的Jaccard重叠度"""
    s1, s2 = set(set1), set(set2)
    intersection = len(s1.intersection(s2))
    union = len(s1.union(s2))
    if union == 0:
        return 0
    return intersection / union


def merge_overlapping_fragments(mol, fragments, threshold=0.6, min_heavy=2, max_heavy=12):
    """合并重叠度>threshold的片段"""
    if len(fragments) <= 1:
        return fragments

    merged = []
    used = [False] * len(fragments)

    for i in range(len(fragments)):
        if used[i]:
            continue
        current = set(fragments[i])

        for j in range(i + 1, len(fragments)):
            if used[j]:
                continue
            overlap = calculate_jaccard_overlap(current, fragments[j])
            if overlap > threshold:
                current = current.union(set(fragments[j]))
                used[j] = True

        # 检查合并后的大小
        h = count_heavy_atoms_in_set(mol, list(current))
        if h > max_heavy:
            # 太大了，重新做大小控制
            current = expand_fg_with_environment(mol, list(current), min_heavy, max_heavy)
        else:
            current = sorted(list(current))

        if count_heavy_atoms_in_set(mol, current) >= min_heavy:
            merged.append(current)
        used[i] = True

    return merged


def return_ifg_with_environment(smiles, min_heavy=2, max_heavy=12, max_heavy_extended=18):
    """
    新FG方案：Ertl/IFG规则 + 环境扩展 + 环补全

    返回: (fragments_list, names_list)
        fragments_list: 每个元素是原子索引列表
        names_list: 每个元素是官能团描述（基于核心原子类型）
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [], []

    # Step 1: 用IFG规则识别官能团核心
    fg_cores = identify_ifg_cores(mol)

    if not fg_cores:
        return [], []

    # Step 2-4: 扩展每个官能团核心到合适大小
    fragments = []

    for core in fg_cores:
        expanded = expand_fg_with_environment(mol, list(core), min_heavy, max_heavy)

        # 环补全：如果片段包含某个环的部分原子，补全整个环
        expanded = complete_rings(mol, expanded)

        h = count_heavy_atoms_in_set(mol, expanded)

        # 过滤太小或太大的片段（使用扩展范围，允许环补全后的较大片段）
        if h < min_heavy or h > max_heavy_extended:
            continue

        fragments.append(expanded)

    # Step 5: 合并重叠片段
    fragments = merge_overlapping_fragments(
        mol, fragments, threshold=0.6, min_heavy=min_heavy, max_heavy=max_heavy_extended
    )

    # Step 6: 同分子去重（基于片段SMILES）
    final_fragments = []
    final_names = []
    seen = set()

    for frag in fragments:
        frag_smiles = get_fragment_smiles_from_mol(mol, frag)
        if frag_smiles and frag_smiles not in seen:
            seen.add(frag_smiles)
            final_fragments.append(frag)
            # 直接使用片段SMILES作为名称
            final_names.append(frag_smiles)

    return final_fragments, final_names


def one_of_k_encoding(x, allowable_set):
    if x not in allowable_set:
        raise Exception("input {0} not in allowable set{1}:".format(x, allowable_set))
    return [x == s for s in allowable_set]


def one_of_k_encoding_unk(x, allowable_set):
    """Maps inputs not in the allowable set to the last element."""
    if x not in allowable_set:
        x = allowable_set[-1]
    return [x == s for s in allowable_set]


def atom_features(atom, use_chirality=True):
    results = (
        one_of_k_encoding_unk(
            atom.GetSymbol(),
            [
                "B",
                "C",
                "N",
                "O",
                "F",
                "Si",
                "P",
                "S",
                "Cl",
                "As",
                "Se",
                "Br",
                "Te",
                "I",
                "At",
                "other",
            ],
        )
        + one_of_k_encoding(atom.GetDegree(), [0, 1, 2, 3, 4, 5, 6])
        + [atom.GetFormalCharge(), atom.GetNumRadicalElectrons()]
        + one_of_k_encoding_unk(
            atom.GetHybridization(),
            [
                Chem.rdchem.HybridizationType.SP,
                Chem.rdchem.HybridizationType.SP2,
                Chem.rdchem.HybridizationType.SP3,
                Chem.rdchem.HybridizationType.SP3D,
                Chem.rdchem.HybridizationType.SP3D2,
                "other",
            ],
        )
        + [atom.GetIsAromatic()]
    )
    results = results + one_of_k_encoding_unk(atom.GetTotalNumHs(), [0, 1, 2, 3, 4])
    if use_chirality:
        try:
            results = (
                results
                + one_of_k_encoding_unk(atom.GetProp("_CIPCode"), ["R", "S"])
                + [atom.HasProp("_ChiralityPossible")]
            )
        except Exception:
            results = results + [False, False] + [atom.HasProp("_ChiralityPossible")]

    return np.array(results)


def etype_features(bond, use_chirality=True):
    bt = bond.GetBondType()
    bond_types = (
        Chem.rdchem.BondType.SINGLE,
        Chem.rdchem.BondType.DOUBLE,
        Chem.rdchem.BondType.TRIPLE,
        Chem.rdchem.BondType.AROMATIC,
    )
    if bt not in bond_types:
        raise ValueError("Unsupported RDKit bond type for RGCN relation: {}".format(bt))
    a = bond_types.index(bt)

    bond_feats_2 = bond.GetIsConjugated()
    if bond_feats_2:
        b = 1
    else:
        b = 0

    bond_feats_3 = bond.IsInRing()
    if bond_feats_3:
        c = 1
    else:
        c = 0

    index = a * 1 + b * 4 + c * 8
    if use_chirality:
        stereo = str(bond.GetStereo())
        stereo = {
            "STEREOCIS": "STEREOZ",
            "STEREOTRANS": "STEREOE",
        }.get(stereo, stereo)
        stereo_types = ("STEREONONE", "STEREOANY", "STEREOZ", "STEREOE")
        if stereo not in stereo_types:
            stereo = "STEREOANY"
        d = stereo_types.index(stereo)
        index = index + d * 16
    return index


def build_molecular_graph(smiles, smask):
    """Encode atoms and directed real bonds; no precomputed structural channels."""
    mol = MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Invalid or empty molecule: {}".format(smiles))
    mask = set(smask)
    sources, targets, relations = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        sources.extend((i, j))
        targets.extend((j, i))
        relations.extend((etype_features(bond),) * 2)
    graph = dgl.graph(
        (th.tensor(sources, dtype=th.int64), th.tensor(targets, dtype=th.int64)),
        num_nodes=mol.GetNumAtoms(),
    )
    graph.ndata["node"] = th.tensor(
        np.asarray([atom_features(atom) for atom in mol.GetAtoms()]), dtype=th.float32
    )
    graph.ndata["smask"] = th.tensor([0.0 if i in mask else 1.0 for i in range(mol.GetNumAtoms())])
    graph.edata["edge"] = th.tensor(relations, dtype=th.int64)
    return graph


def build_mol_graph_data(dataset_smiles, labels_name, smiles_name):
    dataset_gnn = []
    failed_molecule = []
    labels = dataset_smiles[labels_name]
    split_index = dataset_smiles["group"]
    smilesList = dataset_smiles[smiles_name]
    molecule_number = len(smilesList)
    progress = tqdm(
        enumerate(smilesList), total=molecule_number, desc="Base mol graphs", unit="mol"
    )
    for i, smiles in progress:
        try:
            g_rgcn = build_molecular_graph(smiles, smask=[])
            molecule = [smiles, g_rgcn, labels.loc[i], split_index.loc[i]]
            dataset_gnn.append(molecule)
            progress.set_postfix(graphs=len(dataset_gnn), failed=len(failed_molecule))
        except Exception as e:
            progress.write("{} is transformed to mol graph failed! {}".format(smiles, str(e)))
            failed_molecule.append(smiles)
            progress.set_postfix(graphs=len(dataset_gnn), failed=len(failed_molecule))
    print(
        "{}({}) is transformed to mol graph failed!".format(
            failed_molecule[:10], len(failed_molecule)
        )
    )
    return dataset_gnn


# ================= Scaffold Tree 分片算法 =================
# 基于 RDKit rdScaffoldNetwork 生成候选父骨架，用确定性规则选唯一 parent
# 从 Murcko scaffold 开始，逐层剥环直到只剩单环


def scaffold_ring_count(smiles):
    """计算 scaffold 的环数"""
    m = Chem.MolFromSmiles(smiles)
    return rdMolDescriptors.CalcNumRings(m) if m else 0


def build_scaffold_network_for_one_mol(mol):
    """
    为单个分子构建 scaffold network
    返回节点列表和子节点关系字典

    处理策略：
    1. 先尝试直接构建 scaffold network
    2. 如果失败（如 KekulizeException），尝试用 Uncharger 中和电荷后再构建
    3. 仍失败则返回空结果，跳过该分子的 Scaffold Tree 处理

    注意：中和只影响 scaffold 构建，不影响原始分子和训练标签
    """

    def _try_create_network(m):
        params = rdScaffoldNetwork.ScaffoldNetworkParams()
        params.includeGenericScaffolds = False
        params.includeGenericBondScaffolds = False
        params.includeScaffoldsWithoutAttachments = True
        params.includeScaffoldsWithAttachments = False
        net = rdScaffoldNetwork.CreateScaffoldNetwork([m], params)

        nodes = list(net.nodes)
        children = {}

        for e in net.edges:
            if e.type == rdScaffoldNetwork.EdgeType.Fragment:
                children.setdefault(e.beginIdx, []).append(e.endIdx)

        return nodes, children

    # 第一次尝试：直接构建
    try:
        return _try_create_network(mol)
    except Exception:
        pass

    # 第二次尝试：中和电荷后构建
    try:
        uncharger = rdMolStandardize.Uncharger()
        uncharged_mol = uncharger.uncharge(mol)
        return _try_create_network(uncharged_mol)
    except Exception:
        pass

    # 仍失败，返回空结果
    return [], {}


def choose_unique_parent(cur_idx, nodes, children):
    """
    确定性的 Tree 规则选择唯一 parent：
    1) 优先选择 ring_count 恰好减少 1 的 parent（逐层剥环）
    2) 若有多个，选原子数更多的（尽量保留更大骨架）
    3) 再平局，用 canonical SMILES 排序打破
    """
    cur_sm = nodes[cur_idx]
    cur_r = scaffold_ring_count(cur_sm)
    cand_idx = children.get(cur_idx, [])
    if not cand_idx:
        return None

    scored = []
    for j in cand_idx:
        sm = nodes[j]
        m = Chem.MolFromSmiles(sm)
        if m:
            scored.append((j, scaffold_ring_count(sm), m.GetNumAtoms(), sm))

    if not scored:
        return None

    # step1: ring减少1
    target = [x for x in scored if x[1] == cur_r - 1]
    if target:
        target.sort(key=lambda x: (-x[2], x[3]))  # atoms desc, smiles asc
        return target[0][0]

    # step2: 否则选"环数更小但尽量大"的
    smaller = [x for x in scored if x[1] < cur_r]
    smaller.sort(key=lambda x: (-x[1], -x[2], x[3]))  # rings desc, atoms desc, smiles asc
    return smaller[0][0] if smaller else None


def scaffold_tree_path(smiles):
    """
    获取分子的 Scaffold Tree 路径
    从 Murcko scaffold 开始，逐层剥环直到只剩单环

    返回: scaffold SMILES 列表，从大到小
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []

    # 起点：Murcko scaffold
    try:
        murcko = MurckoScaffold.GetScaffoldForMol(mol)
        murcko_sm = Chem.MolToSmiles(murcko)
    except Exception:
        return []

    # 如果 Murcko scaffold 只有0或1个环，直接返回
    if scaffold_ring_count(murcko_sm) <= 1:
        return [murcko_sm] if scaffold_ring_count(murcko_sm) == 1 else []

    # 候选父骨架来自 scaffold network
    nodes, children = build_scaffold_network_for_one_mol(mol)

    if murcko_sm not in nodes:
        # Murcko scaffold 不在 network 中，尝试用 canonical SMILES 匹配
        murcko_canonical = Chem.MolToSmiles(Chem.MolFromSmiles(murcko_sm))
        if murcko_canonical in nodes:
            murcko_sm = murcko_canonical
        else:
            return [murcko_sm]

    idx = nodes.index(murcko_sm)
    path = [murcko_sm]

    # 一直剥到单环
    while scaffold_ring_count(nodes[idx]) > 1:
        nxt = choose_unique_parent(idx, nodes, children)
        if nxt is None:
            break
        idx = nxt
        path.append(nodes[idx])

    return path


def get_scaffold_atom_indices(mol, scaffold_smiles):
    """
    获取 scaffold 在原分子中对应的原子索引
    """
    scaffold_mol = Chem.MolFromSmiles(scaffold_smiles)
    if scaffold_mol is None:
        return []

    # 使用子结构匹配获取原子索引
    match = mol.GetSubstructMatch(scaffold_mol)
    return list(match) if match else []


def return_scaffold_tree_fragments(smiles, min_heavy=2):
    """
    使用 Scaffold Tree 算法返回分子的片段结构

    返回格式与其他切割方法一致：
    - fragments_list: 每个元素是原子索引列表
    - names_list: 每个元素是片段 SMILES
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [], []

    # 获取 scaffold tree 路径
    scaffold_path = scaffold_tree_path(smiles)

    if not scaffold_path:
        return [], []

    fragments_list = []
    names_list = []
    seen_indices = set()  # 用于去重

    for scaffold_sm in scaffold_path:
        atom_indices = get_scaffold_atom_indices(mol, scaffold_sm)

        if not atom_indices:
            continue

        # 检查重原子数
        heavy_count = count_heavy_atoms(mol, atom_indices)
        if heavy_count < min_heavy:
            continue

        # 去重：避免相同的原子索引集合
        indices_tuple = tuple(sorted(atom_indices))
        if indices_tuple in seen_indices:
            continue
        seen_indices.add(indices_tuple)

        fragments_list.append(sorted(atom_indices))
        names_list.append(scaffold_sm)

    return fragments_list, names_list


def build_mol_graph_data_for_scaffold_tree(dataset_smiles, labels_name, smiles_name, min_heavy=2):
    """
    使用 Scaffold Tree 算法构建分子图数据
    """
    dataset_gnn = []
    failed_molecule = []
    labels = dataset_smiles[labels_name]
    split_index = dataset_smiles["group"]
    smilesList = dataset_smiles[smiles_name]
    molecule_number = len(smilesList)

    progress = tqdm(
        enumerate(smilesList),
        total=molecule_number,
        desc="Scaffold Tree graphs",
        unit="mol",
    )
    for i, smiles in progress:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            failed_molecule.append(smiles)
            progress.set_postfix(fragments=len(dataset_gnn), failed=len(failed_molecule))
            continue

        # 获取 scaffold tree 片段
        fragments, frag_names = return_scaffold_tree_fragments(smiles, min_heavy=min_heavy)

        if not fragments:
            progress.write(
                f"{i + 1}/{molecule_number}: {smiles} - No valid Scaffold Tree fragments"
            )
            progress.set_postfix(fragments=len(dataset_gnn), failed=len(failed_molecule))
            continue

        for j, (frag_atoms, frag_name) in enumerate(zip(fragments, frag_names)):
            try:
                g_rgcn = build_molecular_graph(smiles, smask=frag_atoms)
                molecule = [
                    smiles,
                    g_rgcn,
                    labels.loc[i],
                    split_index.loc[i],
                    frag_atoms,
                    frag_name,
                ]
                dataset_gnn.append(molecule)
                progress.set_postfix(fragments=len(dataset_gnn), failed=len(failed_molecule))
            except Exception as e:
                progress.write("{} transform failed (Scaffold Tree): {}".format(smiles, str(e)))
                failed_molecule.append(smiles)
                progress.set_postfix(fragments=len(dataset_gnn), failed=len(failed_molecule))

    print("Total failed (Scaffold Tree): {}({})".format(failed_molecule[:10], len(failed_molecule)))
    return dataset_gnn


def build_mol_graph_data_for_fg(dataset_smiles, labels_name, smiles_name, task_name):
    """
    使用新的Ertl/IFG规则 + 环境扩展方案构建FG图数据
    片段大小控制在5-12重原子
    """
    dataset_gnn = []
    failed_molecule = []
    labels = dataset_smiles[labels_name]
    split_index = dataset_smiles["group"]
    smilesList = dataset_smiles[smiles_name]
    molecule_number = len(smilesList)

    progress = tqdm(enumerate(smilesList), total=molecule_number, desc="FG graphs", unit="mol")
    for i, smiles in progress:
        # 使用新的IFG方案
        fg_masks, fg_names = return_ifg_with_environment(
            smiles, min_heavy=2, max_heavy=12, max_heavy_extended=18
        )

        if not fg_masks:
            progress.write(f"{i + 1}/{molecule_number}: {smiles} - No valid FG found")
            progress.set_postfix(fragments=len(dataset_gnn), failed=len(failed_molecule))
            continue

        for j, (fg_mask_j, fg_name_j) in enumerate(zip(fg_masks, fg_names)):
            try:
                g_rgcn = build_molecular_graph(smiles, smask=fg_mask_j)
                molecule = [
                    smiles,
                    g_rgcn,
                    labels.loc[i],
                    split_index.loc[i],
                    fg_mask_j,
                    fg_name_j,
                ]
                dataset_gnn.append(molecule)
                progress.set_postfix(fragments=len(dataset_gnn), failed=len(failed_molecule))
            except Exception as e:
                progress.write("{} transform failed: {}".format(smiles, str(e)))
                failed_molecule.append(smiles)
                progress.set_postfix(fragments=len(dataset_gnn), failed=len(failed_molecule))

    print("Total failed: {}({})".format(failed_molecule, len(failed_molecule)))
    return dataset_gnn


def build_mol_graph_data_for_brics(dataset_smiles, labels_name, smiles_name, min_heavy_atoms=2):
    """
    使用改进的BRICS算法构建分子图数据
    避免产生过小片段（如单原子*C*），自动合并小片段到邻居

    参数:
        min_heavy_atoms: 最小重原子数阈值，默认2（去除单原子片段）
    """
    dataset_gnn = []
    failed_molecule = []
    labels = dataset_smiles[labels_name]
    split_index = dataset_smiles["group"]
    smilesList = dataset_smiles[smiles_name]
    molecule_number = len(smilesList)

    progress = tqdm(enumerate(smilesList), total=molecule_number, desc="BRICS graphs", unit="mol")
    for i, smiles in progress:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            failed_molecule.append(smiles)
            progress.set_postfix(fragments=len(dataset_gnn), failed=len(failed_molecule))
            continue

        # 使用改进的BRICS分片
        brics_frags, brics_smiles = brics_fragments_no_tiny(smiles, min_heavy_atoms=min_heavy_atoms)

        if not brics_frags:
            progress.write(f"{i + 1}/{molecule_number}: {smiles} - No valid BRICS fragments")
            progress.set_postfix(fragments=len(dataset_gnn), failed=len(failed_molecule))
            continue

        for j, (frag_atoms, frag_smi) in enumerate(zip(brics_frags, brics_smiles)):
            try:
                g_rgcn = build_molecular_graph(smiles, smask=frag_atoms)
                molecule = [
                    smiles,
                    g_rgcn,
                    labels.loc[i],
                    split_index.loc[i],
                    frag_atoms,
                    frag_smi,
                ]
                dataset_gnn.append(molecule)
                progress.set_postfix(fragments=len(dataset_gnn), failed=len(failed_molecule))
            except Exception as e:
                progress.write("{} transform failed (BRICS): {}".format(smiles, str(e)))
                failed_molecule.append(smiles)
                progress.set_postfix(fragments=len(dataset_gnn), failed=len(failed_molecule))

    print("Total failed (BRICS): {}({})".format(failed_molecule[:10], len(failed_molecule)))
    return dataset_gnn


def built_mol_graph_data_and_save(
    task_name="None",
    origin_data_path="practice.csv",
    labels_name="label",
    smiles_name="smiles",  # 【可更换】SMILES列名，默认为'smiles'
    save_g_path="No_name_mol_graph.bin",
    save_g_group_path="No_name_mol_graph_group.csv",
    save_g_for_scaffold_tree_path="No_name_mol_graph_for_scaffold_tree.bin",
    save_g_smask_for_scaffold_tree_path="No_name_mol_graph_smask_for_scaffold_tree.npy",
    save_g_group_for_scaffold_tree_path="No_name_mol_graph_group_for_scaffold_tree.csv",
    save_g_for_fg_path="No_name_mol_graph_for_fg.bin",
    save_g_smask_for_fg_path="No_name_mol_graph_smask_for_fg.npy",
    save_g_group_for_fg_path="No_name_mol_graph_group_for_fg.csv",
    save_g_for_brics_path="No_name_mol_graph_for_brics.bin",
    save_g_smask_for_brics_path="No_name_mol_graph_smask_for_brics.npy",
    save_g_group_for_brics_path="No_name_mol_graph_group_for_brics.csv",
):
    data_origin = pd.read_csv(origin_data_path, index_col=None)
    required_columns = {smiles_name, labels_name, "group"}
    missing_columns = sorted(required_columns - set(data_origin.columns))
    if missing_columns:
        raise ValueError("Input CSV is missing columns: {}".format(missing_columns))

    data_set_gnn = build_mol_graph_data(
        dataset_smiles=data_origin, labels_name=labels_name, smiles_name=smiles_name
    )
    if not data_set_gnn:
        raise ValueError("No valid molecule graphs were generated from {}".format(origin_data_path))

    smiles, g_rgcn, labels, split_index = map(list, zip(*data_set_gnn))
    graph_labels = {"labels": th.tensor(labels)}
    split_index_pd = pd.DataFrame(columns=["smiles", "group"])
    split_index_pd.smiles = smiles
    split_index_pd.group = split_index
    split_index_pd.to_csv(save_g_group_path, index=False, columns=None)
    print("Molecules graph is saved!")
    save_graphs(save_g_path, g_rgcn, graph_labels)

    # ========== Scaffold Tree 分片 ==========
    print("[INFO] 开始构建 Scaffold Tree 分片图数据...")
    data_set_gnn_for_scaffold_tree = build_mol_graph_data_for_scaffold_tree(
        dataset_smiles=data_origin,
        labels_name=labels_name,
        smiles_name=smiles_name,
        min_heavy=2,
    )
    if len(data_set_gnn_for_scaffold_tree) == 0:
        print("[WARN] Scaffold Tree dataset empty, skip saving Scaffold Tree graphs.")
    else:
        smiles, g_rgcn, labels, split_index, smask, frag_smiles = map(
            list, zip(*data_set_gnn_for_scaffold_tree)
        )
        graph_labels = {"labels": th.tensor(labels)}
        split_index_pd = pd.DataFrame(columns=["smiles", "group", "sub_name"])
        split_index_pd.smiles = smiles
        split_index_pd.group = split_index
        split_index_pd.sub_name = frag_smiles
        split_index_pd.to_csv(save_g_group_for_scaffold_tree_path, index=False, columns=None)
        smask_np = np.array(smask, dtype=object)
        np.save(save_g_smask_for_scaffold_tree_path, smask_np)
        print(f"Molecules graph for Scaffold Tree is saved! Total: {len(smiles)} fragments")
        save_graphs(save_g_for_scaffold_tree_path, g_rgcn, graph_labels)

    # ========== FG 官能团分片 ==========
    print("[INFO] 开始构建 FG 官能团分片图数据...")
    data_set_gnn_for_fg = build_mol_graph_data_for_fg(
        dataset_smiles=data_origin,
        labels_name=labels_name,
        smiles_name=smiles_name,
        task_name=task_name,
    )
    if len(data_set_gnn_for_fg) == 0:
        print("[WARN] FG dataset empty, skip saving FG graphs.")
    else:
        smiles, g_rgcn, labels, split_index, fg_mask, fg_name = map(list, zip(*data_set_gnn_for_fg))
        graph_labels = {"labels": th.tensor(labels)}
        split_index_pd = pd.DataFrame(columns=["smiles", "group", "sub_name"])
        split_index_pd.smiles = smiles
        split_index_pd.group = split_index
        split_index_pd.sub_name = fg_name
        split_index_pd.to_csv(save_g_group_for_fg_path, index=False, columns=None)
        fg_mask_np = np.array(fg_mask, dtype=object)
        np.save(save_g_smask_for_fg_path, fg_mask_np)
        print(f"Molecules graph for FG is saved! Total: {len(smiles)} fragments")
        save_graphs(save_g_for_fg_path, g_rgcn, graph_labels)

    # ========== BRICS分片（改进版，避免过小片段） ==========
    print("[INFO] 开始构建BRICS分片图数据...")
    data_set_gnn_for_brics = build_mol_graph_data_for_brics(
        dataset_smiles=data_origin,
        labels_name=labels_name,
        smiles_name=smiles_name,
        min_heavy_atoms=2,  # 去除单原子片段
    )
    if len(data_set_gnn_for_brics) == 0:
        print("[WARN] BRICS dataset empty, skip saving BRICS graphs.")
    else:
        smiles, g_rgcn, labels, split_index, smask, frag_smiles = map(
            list, zip(*data_set_gnn_for_brics)
        )
        graph_labels = {"labels": th.tensor(labels)}
        split_index_pd = pd.DataFrame(columns=["smiles", "group", "sub_name"])
        split_index_pd.smiles = smiles
        split_index_pd.group = split_index
        split_index_pd.sub_name = frag_smiles
        split_index_pd.to_csv(save_g_group_for_brics_path, index=False, columns=None)
        smask_np = np.array(smask, dtype=object)
        np.save(save_g_smask_for_brics_path, smask_np)
        print(f"Molecules graph for BRICS is saved! Total: {len(smiles)} fragments")
        save_graphs(save_g_for_brics_path, g_rgcn, graph_labels)


def get_fragment_smiles(mol_smiles, atom_indices):
    """从分子SMILES和原子索引提取片段SMILES"""
    try:
        if not hasattr(atom_indices, "__iter__") or len(atom_indices) == 0:
            return ""
        mol = Chem.MolFromSmiles(mol_smiles)
        if mol is None:
            return ""
        atom_indices = sorted(list(atom_indices))
        atom_map = {idx: i for i, idx in enumerate(atom_indices)}
        emol = Chem.RWMol()
        for idx in atom_indices:
            atom = mol.GetAtomWithIdx(idx)
            new_atom = Chem.Atom(atom.GetAtomicNum())
            new_atom.SetFormalCharge(atom.GetFormalCharge())
            new_atom.SetIsAromatic(atom.GetIsAromatic())
            emol.AddAtom(new_atom)
        for bond in mol.GetBonds():
            begin_idx = bond.GetBeginAtomIdx()
            end_idx = bond.GetEndAtomIdx()
            if begin_idx in atom_map and end_idx in atom_map:
                emol.AddBond(atom_map[begin_idx], atom_map[end_idx], bond.GetBondType())
        try:
            Chem.SanitizeMol(emol)
            return Chem.MolToSmiles(emol)
        except Exception:
            return Chem.MolToSmiles(emol, sanitize=False)
    except Exception:
        return ""


def load_graph_from_csv_bin_for_splited(
    bin_path="g_atom.bin", group_path="g_group.csv", smask_path=None
):
    data = pd.read_csv(group_path)
    required_columns = {"smiles", "group"}
    missing_columns = sorted(required_columns - set(data.columns))
    if missing_columns:
        raise ValueError("Group file is missing columns: {}".format(missing_columns))
    smiles = data.smiles.values
    group = data.group.to_list()

    homog, detailed_information = load_graphs(bin_path)
    labels = detailed_information["labels"]
    if not (len(smiles) == len(group) == len(homog) == len(labels)):
        raise ValueError(
            "Graph data are misaligned: smiles={}, groups={}, graphs={}, labels={}".format(
                len(smiles), len(group), len(homog), len(labels)
            )
        )

    # load smask
    if smask_path is None:
        smask = [-1 for x in range(len(group))]
    else:
        smask = np.load(smask_path, allow_pickle=True)
    if len(smask) != len(homog):
        raise ValueError(
            "Graph/mask count mismatch: graphs={}, masks={}".format(len(homog), len(smask))
        )

    unknown_groups = sorted(set(group) - {"training", "valid", "test"})
    if unknown_groups:
        raise ValueError("Unknown dataset groups: {}".format(unknown_groups))

    # 生成片段SMILES替代sub_name
    fragment_smiles = []
    for i in range(len(smiles)):
        frag_smi = get_fragment_smiles(smiles[i], smask[i])
        fragment_smiles.append(frag_smi)
        if (i + 1) % 50000 == 0:
            print("  片段SMILES生成进度: {}/{}".format(i + 1, len(smiles)))

    # calculate not_use index
    train_index = []
    val_index = []
    test_index = []
    for index, group_index in enumerate(group):
        if group_index == "training":
            train_index.append(index)
        if group_index == "valid":
            val_index.append(index)
        if group_index == "test":
            test_index.append(index)
    task_number = 1
    train_set = []
    val_set = []
    test_set = []
    for i in train_index:
        molecule = [smiles[i], homog[i], labels[i], smask[i], fragment_smiles[i]]
        train_set.append(molecule)

    for i in val_index:
        molecule = [smiles[i], homog[i], labels[i], smask[i], fragment_smiles[i]]
        val_set.append(molecule)

    for i in test_index:
        molecule = [smiles[i], homog[i], labels[i], smask[i], fragment_smiles[i]]
        test_set.append(molecule)
    print(len(train_set), len(val_set), len(test_set), task_number)
    return train_set, val_set, test_set, task_number


# ================= Core + R-group 分解模块 =================
# 用于在推理阶段计算 core+R 的联合归因


def get_murcko_core(smiles):
    """
    获取分子的 Murcko scaffold 作为 core

    返回:
        core_smiles: core 的 SMILES
        core_atoms: core 在原分子中的原子索引列表
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, []

    try:
        core_mol = MurckoScaffold.GetScaffoldForMol(mol)
        core_smiles = Chem.MolToSmiles(core_mol)

        # 获取 core 在原分子中的原子索引
        match = mol.GetSubstructMatch(core_mol)
        if not match:
            # 尝试用 canonical SMILES 重新匹配
            core_mol_canonical = Chem.MolFromSmiles(core_smiles)
            match = mol.GetSubstructMatch(core_mol_canonical)

        core_atoms = list(match) if match else []
        return core_smiles, core_atoms
    except Exception:
        return None, []


def get_rgroup_atoms(smiles, core_atoms):
    """
    根据 core_atoms 计算 R-group 原子索引

    策略：
    1. 找出所有非 core 的原子
    2. 按连通性分组，每个连通分量是一个 R-group
    3. 按与 core 的连接点位置命名 R1, R2, ...

    返回:
        r_groups: dict, {'R1': [atom_indices], 'R2': [atom_indices], ...}
        attachment_points: dict, {'R1': core_atom_idx, 'R2': core_atom_idx, ...}
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}, {}

    core_set = set(core_atoms)
    all_atoms = set(range(mol.GetNumAtoms()))
    non_core_atoms = all_atoms - core_set

    if not non_core_atoms:
        return {}, {}

    # 构建非 core 原子的连通分量
    visited = set()
    r_groups = {}
    attachment_points = {}
    r_idx = 1

    def bfs_component(start_atom):
        """BFS 找出一个连通分量"""
        component = set()
        queue = [start_atom]
        attach_point = None

        while queue:
            atom_idx = queue.pop(0)
            if atom_idx in visited:
                continue
            visited.add(atom_idx)
            component.add(atom_idx)

            atom = mol.GetAtomWithIdx(atom_idx)
            for neighbor in atom.GetNeighbors():
                neighbor_idx = neighbor.GetIdx()
                if neighbor_idx in core_set:
                    # 找到与 core 的连接点
                    if attach_point is None:
                        attach_point = neighbor_idx
                elif neighbor_idx not in visited and neighbor_idx in non_core_atoms:
                    queue.append(neighbor_idx)

        return component, attach_point

    # 按与 core 连接点的原子索引排序，确保命名一致性
    components_with_attach = []
    for atom_idx in non_core_atoms:
        if atom_idx not in visited:
            component, attach_point = bfs_component(atom_idx)
            if component:
                components_with_attach.append((attach_point or 0, component, attach_point))

    # 按连接点排序
    components_with_attach.sort(key=lambda x: x[0])

    for _, component, attach_point in components_with_attach:
        r_name = f"R{r_idx}"
        r_groups[r_name] = sorted(list(component))
        attachment_points[r_name] = attach_point
        r_idx += 1

    return r_groups, attachment_points


def decompose_molecule_core_r(smiles):
    """
    对单个分子进行 core + R-group 分解

    返回:
        result: dict 包含:
            - core_smiles: core 的 SMILES
            - core_atoms: core 原子索引列表
            - r_groups: {'R1': [atoms], 'R2': [atoms], ...}
            - r_smiles: {'R1': 'smiles', 'R2': 'smiles', ...}
            - attachment_points: {'R1': core_atom_idx, ...}
    """
    # 获取 core
    core_smiles, core_atoms = get_murcko_core(smiles)

    if not core_smiles or not core_atoms:
        return None

    # 获取 R-groups
    r_groups, attachment_points = get_rgroup_atoms(smiles, core_atoms)

    # 生成每个 R-group 的 SMILES
    mol = Chem.MolFromSmiles(smiles)
    r_smiles = {}
    for r_name, r_atoms in r_groups.items():
        r_smi = get_fragment_smiles_from_mol(mol, r_atoms)
        r_smiles[r_name] = r_smi if r_smi else ""

    return {
        "core_smiles": core_smiles,
        "core_atoms": core_atoms,
        "r_groups": r_groups,
        "r_smiles": r_smiles,
        "attachment_points": attachment_points,
    }


def build_core_r_data(smiles_list):
    """
    对分子列表进行 core + R-group 分解

    返回:
        core_r_data: list of dict, 每个分子一个 dict
    """
    core_r_data = []

    for i, smiles in enumerate(smiles_list):
        result = decompose_molecule_core_r(smiles)
        if result:
            result["smiles"] = smiles
            result["mol_idx"] = i
            # Python hash() is randomized per process; use a stable content ID.
            result["core_id"] = hashlib.sha256(result["core_smiles"].encode("utf-8")).hexdigest()[
                :16
            ]
        else:
            result = {
                "smiles": smiles,
                "mol_idx": i,
                "core_smiles": None,
                "core_atoms": [],
                "r_groups": {},
                "r_smiles": {},
                "attachment_points": {},
                "core_id": None,
            }
        core_r_data.append(result)

        if (i + 1) % 1000 == 0:
            print(f"  Core+R 分解进度: {i + 1}/{len(smiles_list)}")

    return core_r_data


def save_core_r_data(core_r_data, output_path):
    """
    保存 core+R 分解数据到文件 (JSON Lines 格式)
    """
    with open(output_path, "w") as f:
        for item in core_r_data:
            serializable = {
                "smiles": item["smiles"],
                "mol_idx": item["mol_idx"],
                "core_smiles": item["core_smiles"],
                "core_atoms": item["core_atoms"],
                "r_groups": item["r_groups"],
                "r_smiles": item["r_smiles"],
                "attachment_points": item["attachment_points"],
                "core_id": item["core_id"],
            }
            f.write(json.dumps(serializable) + "\n")
    print(f"Core+R 数据已保存到: {output_path}")


def load_core_r_data(input_path):
    """
    加载 core+R 分解数据
    """
    core_r_data = []
    with open(input_path, "r") as f:
        for line in f:
            item = json.loads(line.strip())
            core_r_data.append(item)
    return core_r_data
