import argparse
import pandas as pd
from pathlib import Path

# 原始 PPB 数值保留于图缓存，分类标签由统一边界规则生成。
# python build_graph_dataset.py --task_name PPB_combined --label_col PPB_combined
# 骨架划分: python build_graph_dataset.py --task_name PPB_combined --label_col PPB_combined --split_type scaffold


def main():
    parser = argparse.ArgumentParser(
        description="Build real-bond graphs and audit PPB four-grade labels"
    )
    parser.add_argument("--task_name", type=str, required=True, help="任务名称（对应CSV文件名）")
    parser.add_argument(
        "--split_type",
        type=str,
        default="random",
        choices=["random", "scaffold"],
        help="数据划分方式: random(随机划分) 或 scaffold(骨架划分)",
    )
    parser.add_argument("--label_col", type=str, default=None, help="标签列名，默认与task_name相同")
    parser.add_argument(
        "--molecules_only",
        action="store_true",
        help="Build molecular graphs and class audit; skip fragment enumeration",
    )
    parser.add_argument(
        "--data_root",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
        help="project data directory containing origin_data and graph_data",
    )
    args = parser.parse_args()

    from build_data import (
        build_core_r_data,
        built_mol_graph_data_and_save,
        save_core_r_data,
    )
    from model_schema import GRAPH_DATA_TAG
    from ppb_task import ppb_classes, label_contract

    task = args.task_name
    split_type = args.split_type
    graph_task = f"{task}_{GRAPH_DATA_TAG}"
    label_col = args.label_col if args.label_col else task  # 默认标签列名与任务名相同
    data_root = args.data_root.resolve()
    origin_data_dir = data_root / "origin_data"
    graph_data_dir = data_root / "graph_data"
    graph_data_dir.mkdir(parents=True, exist_ok=True)

    # 根据划分方式选择输入文件和输出文件后缀
    if split_type == "scaffold":
        input_csv = origin_data_dir / "{}_scaffold.csv".format(task)
        suffix = "_scaffold"
        print(f"使用骨架划分数据: {input_csv}")
    else:
        input_csv = origin_data_dir / "{}.csv".format(task)
        suffix = ""
        print(f"使用随机划分数据: {input_csv}")

    # 基础分子图
    output_g_path = graph_data_dir / "{}{}.bin".format(graph_task, suffix)
    output_g_group_path = graph_data_dir / "{}{}_group.csv".format(graph_task, suffix)
    source_frame = pd.read_csv(input_csv)
    if set(source_frame["group"]) - {"training", "valid", "test"}:
        raise ValueError("Preserve a source split using training/valid/test groups")
    classes = ppb_classes(source_frame[label_col].to_numpy())
    audit = dict(
        target_contract=label_contract(),
        counts=pd.crosstab(source_frame["group"], classes)
        .reindex(columns=range(4), fill_value=0)
        .to_dict(orient="index"),
    )
    import json

    (graph_data_dir / f"{graph_task}{suffix}_class_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.molecules_only:
        import torch
        from dgl.data.utils import save_graphs
        from build_data import build_molecular_graph

        graphs = [build_molecular_graph(smiles, []) for smiles in source_frame["smiles"]]
        save_graphs(
            str(output_g_path),
            graphs,
            {
                "labels": torch.tensor(source_frame[label_col].to_numpy(), dtype=torch.float64),
                "ppb_class": torch.tensor(classes, dtype=torch.long),
            },
        )
        source_frame[["smiles", "group"]].to_csv(output_g_group_path, index=False)
        print(f"Saved {len(graphs)} molecular graphs; class counts: {audit['counts']}")
        return

    # Scaffold Tree切割（替代原Murcko）
    output_g_for_scaffold_tree_path = graph_data_dir / "{}{}_for_scaffold_tree.bin".format(
        graph_task, suffix
    )
    output_g_group_for_scaffold_tree_path = (
        graph_data_dir / "{}{}_group_for_scaffold_tree.csv".format(graph_task, suffix)
    )
    output_g_smask_for_scaffold_tree_path = (
        graph_data_dir / "{}{}_smask_for_scaffold_tree.npy".format(graph_task, suffix)
    )

    # FG官能团切割
    output_g_for_fg_path = graph_data_dir / "{}{}_for_fg.bin".format(graph_task, suffix)
    output_g_group_for_fg_path = graph_data_dir / "{}{}_group_for_fg.csv".format(graph_task, suffix)
    output_g_smask_for_fg_path = graph_data_dir / "{}{}_smask_for_fg.npy".format(graph_task, suffix)

    # BRICS切割（改进版，避免过小片段）
    output_g_for_brics_path = graph_data_dir / "{}{}_for_brics.bin".format(graph_task, suffix)
    output_g_group_for_brics_path = graph_data_dir / "{}{}_group_for_brics.csv".format(
        graph_task, suffix
    )
    output_g_smask_for_brics_path = graph_data_dir / "{}{}_smask_for_brics.npy".format(
        graph_task, suffix
    )

    print(f"输出文件后缀: {suffix if suffix else '(无后缀)'}")
    print(f"real-bond graph data name: {graph_task}")
    print("=" * 50)

    built_mol_graph_data_and_save(
        task_name=task,
        origin_data_path=str(input_csv),
        labels_name=label_col,
        save_g_path=str(output_g_path),
        save_g_group_path=str(output_g_group_path),
        save_g_for_scaffold_tree_path=str(output_g_for_scaffold_tree_path),
        save_g_smask_for_scaffold_tree_path=str(output_g_smask_for_scaffold_tree_path),
        save_g_group_for_scaffold_tree_path=str(output_g_group_for_scaffold_tree_path),
        save_g_for_fg_path=str(output_g_for_fg_path),
        save_g_smask_for_fg_path=str(output_g_smask_for_fg_path),
        save_g_group_for_fg_path=str(output_g_group_for_fg_path),
        save_g_for_brics_path=str(output_g_for_brics_path),
        save_g_smask_for_brics_path=str(output_g_smask_for_brics_path),
        save_g_group_for_brics_path=str(output_g_group_for_brics_path),
    )

    # ========== Core + R-group 分解 ==========
    print("=" * 50)
    print("[INFO] 开始 Core + R-group 分解...")

    # 只使用成功构图后保存的记录，确保 graph/group/Core+R 顺序完全一致。
    successful_group_data = pd.read_csv(output_g_group_path)
    required_columns = {"smiles", "group"}
    missing_columns = required_columns - set(successful_group_data.columns)
    if missing_columns:
        raise ValueError("成功构图group文件缺少必要列: {}".format(sorted(missing_columns)))
    smiles_list = successful_group_data["smiles"].tolist()

    # 进行 core+R 分解
    core_r_data = build_core_r_data(smiles_list)

    if len(core_r_data) != len(successful_group_data):
        raise ValueError(
            "Core+R与成功构图记录数量不一致: core_r={}, group={}".format(
                len(core_r_data), len(successful_group_data)
            )
        )
    for graph_idx, (smiles, core_r_item) in enumerate(zip(smiles_list, core_r_data)):
        if core_r_item.get("smiles") != smiles:
            raise ValueError(
                "Core+R顺序错位: graph_idx={}, group_smiles={}, core_r_smiles={}".format(
                    graph_idx, smiles, core_r_item.get("smiles")
                )
            )

    # 保存结果
    output_core_r_path = graph_data_dir / "{}{}_core_r.jsonl".format(graph_task, suffix)
    save_core_r_data(core_r_data, str(output_core_r_path))

    # 统计信息
    valid_count = sum(1 for item in core_r_data if item["core_smiles"] is not None)
    total_r_groups = sum(len(item["r_groups"]) for item in core_r_data)
    unique_cores = len(set(item["core_smiles"] for item in core_r_data if item["core_smiles"]))

    print("Core+R 分解完成:")
    print(f"  - 总分子数: {len(core_r_data)}")
    print(f"  - 有效分解: {valid_count}")
    print(f"  - 唯一 core 数: {unique_cores}")
    print(f"  - 总 R-group 数: {total_r_groups}")


if __name__ == "__main__":
    main()
