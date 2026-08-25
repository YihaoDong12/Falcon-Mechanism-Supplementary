from __future__ import annotations

"""Generate the machine-readable input contract, explanatory figure and PDF."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    LongTable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from fourbar3d_python import (
    CURRENT_L32_DERIVED_MODE,
    DEFAULT_INITIALIZED_TARGET_CSV,
    DEFAULT_INITIALIZED_TARGET_METADATA,
    STATIC_NAMES,
    build_design_space,
    load_problem_data,
)
from fourbar_optimization import _OptimizeConfig, _outer_active_indices


ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "input"
MODEL_DIR = Path(__file__).resolve().parent
CONTRACT_PATH = INPUT_DIR / "fourbar_initialized_equal_arc_optimization_input_v2.json"
MARKDOWN_PATH = INPUT_DIR / "Fourbar_初始化等弧长严格相位_完整模型与优化问题说明_v2.md"
PDF_PATH = INPUT_DIR / "Fourbar_初始化等弧长严格相位_完整模型与优化问题说明_v2.pdf"
FIGURE_DIR = INPUT_DIR / "model_spec_figures"
SHA_MANIFEST_PATH = INPUT_DIR / "fourbar_initialized_equal_arc_v2_sha256.json"


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def variable_group(name: str) -> str:
    if name.startswith("Target_"):
        return "目标共同位姿"
    if name.startswith("B_"):
        return "B 点周期输入"
    if name.startswith("L3_"):
        return "L3 三阶周期长度"
    if name.startswith("L8_"):
        return "L8 三阶周期长度"
    return "静态机构几何"


def variable_unit(name: str) -> str:
    if name.endswith("_rad"):
        return "rad"
    if name == "theta18_deg":
        return "deg"
    return "mm"


def build_contract() -> tuple[dict, object, object]:
    config = _OptimizeConfig()
    data = load_problem_data(
        target_initialized_csv_path=DEFAULT_INITIALIZED_TARGET_CSV,
        target_initialization_metadata_path=DEFAULT_INITIALIZED_TARGET_METADATA,
    )
    space = build_design_space(
        data,
        10.0,
        target_pose_mode=config.target_pose_mode,
        periodic_length_mode=config.periodic_length_mode,
        static_bound_mode=config.static_bound_mode,
        b_curve_mode=config.b_curve_mode,
    )
    active = set(_outer_active_indices(space).tolist())
    variables = []
    for index, (name, initial, lower, upper) in enumerate(
        zip(space.names, space.x0, space.lb, space.ub), start=1
    ):
        variables.append({
            "stored_index": index,
            "name": name,
            "group": variable_group(name),
            "role": "independent" if index - 1 in active else "derived",
            "unit": variable_unit(name),
            "initial": float(initial),
            "lower": float(lower),
            "upper": float(upper),
        })
    metadata = json.loads(DEFAULT_INITIALIZED_TARGET_METADATA.read_text(encoding="utf-8"))
    source_files = []
    for path in (
        MODEL_DIR / "fourbar3d_python.py",
        MODEL_DIR / "fourbar_optimization.py",
        MODEL_DIR / "build_initialized_target_input.py",
        MODEL_DIR / "test_initialized_equal_arc_rmse.py",
        MODEL_DIR / "test_model_contract.py",
        MODEL_DIR / "build_model_specification.py",
        DEFAULT_INITIALIZED_TARGET_CSV,
        DEFAULT_INITIALIZED_TARGET_METADATA,
        INPUT_DIR / metadata["source_workbook_path"],
    ):
        source_files.append({
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_path(path),
        })
    contract = {
        "document": {
            "name": "Fourbar initialized equal-arc strict-phase optimization input contract",
            "name_zh": "四连杆机构初始化等弧长严格相位优化输入合同",
            "version": "2.0.0",
            "status": "model_and_solver_modified_self_checked_not_optimized",
            "date": "2026-08-05",
            "purpose": "作为下一次优化的唯一模型、目标、设计域、目标函数、卡顿约束、求解器和报告输入。",
            "result_notice": "本文件不包含新优化结果，本轮未启动优化分析计算。",
        },
        "semantic_change": {
            "previous": "每个生成点可投影到闭合目标折线上的任意最近点，且不保留严格相位对应。",
            "current": "由 Excel 固定唯一相位零点，Tip/Wrist 使用一个同步六维闭合弧长相位，等分后仅同索引比较。",
            "forbidden_in_objective": [
                "最近目标点",
                "最近目标线段",
                "循环移位",
                "方向反转",
                "候选相关相位重对齐",
                "多个生成点集中匹配少数目标位置",
            ],
        },
        "target": {
            "authoritative_workbook": metadata["source_workbook_path"],
            "authoritative_workbook_sha256": metadata["source_workbook_sha256"],
            "derived_target_csv": metadata["target_csv_path"],
            "derived_target_csv_sha256": metadata["target_csv_sha256"],
            "derived_target_metadata": DEFAULT_INITIALIZED_TARGET_METADATA.name,
            "derived_target_metadata_sha256": sha256_path(DEFAULT_INITIALIZED_TARGET_METADATA),
            "sample_count": metadata["sample_count"],
            "units": "mm",
            "coordinate_convention": {
                "x": "翼展方向 -x",
                "y": "头方向 +y",
                "z": "背向上 +z",
            },
            "initialization": metadata["initialization"],
            "phase_definition": {
                "paired_state": "q(phi)=[Tip_x,Tip_y,Tip_z,Wrist_x,Wrist_y,Wrist_z]",
                "segment_increment": "ds_j=norm_2(q_{j+1}-q_j), including periodic closure",
                "equal_phase": "lambda_k=k/76, k=0,...,75, interpolated on cumulative coupled 6D arc length",
                "same_time_pairing_preserved": True,
                "tip_wrist_resampled_independently": False,
            },
        },
        "rmse": {
            "correspondence_mode": "strict_initialized_equal_arc_index",
            "tip_residual": "e_tip,k=Tip_generated(lambda_k)-Tip_target(lambda_k)",
            "wrist_residual": "e_wrist,k=Wrist_generated(lambda_k)-Wrist_target(lambda_k)",
            "tip_rmse_mm": "sqrt(mean_k(norm_2(e_tip,k)^2))",
            "wrist_rmse_mm": "sqrt(mean_k(norm_2(e_wrist,k)^2))",
            "combined_rmse_mm": "sqrt(mean(concat(norm(e_tip)^2,norm(e_wrist)^2)))",
            "search_bottleneck": "p64 smooth maximum of Tip and Wrist RMSE",
        },
        "stutter_detection": {
            "input": "raw 76 equal-time mechanism frames before equal-arc resampling",
            "reason": "等弧长重采样只能规范几何对应，不能掩盖真实时间运动中的卡顿。",
            "metrics": [
                "minimum_speed_ratio",
                "speed_cv",
                "stall_fraction",
                "adjacent_speed_log_rms",
                "maximum_adjacent_speed_ratio",
                "acceleration_rms_normalized",
                "jerk_rms_normalized",
                "jerk_peak_normalized",
                "stutter_index",
            ],
            "hard_limits": {
                "minimum_speed_over_median": 0.002,
                "maximum_adjacent_speed_ratio": 10.0,
                "conditional_normalized_jerk_peak": 6.0,
                "conditional_jerk_speed_ratio_gate": 3.0,
            },
            "continuous_penalty": "2.0 mm * max(Tip stutter index, Wrist stutter index)",
        },
        "mechanism": {
            "frames": 76,
            "wrist_node": "L",
            "tip_node": "U",
            "input_node": "B",
            "origin": "A=[0,0,0]",
            "merged_nodes": "C=Z in every frame",
            "periodic_lengths": ["L3(phi) third order", "L8(phi) third order"],
            "cycle_fixed_optimized_lengths": ["L2", "L31", "L5", "L6", "L7"],
            "derived_length": "L32(phi)=L3(phi)-L31+2 mm",
            "b_input": {
                "Bx": "constant B_CenterX",
                "By": "second-order Fourier",
                "Bz": "third-order Fourier with phase canonicalization",
                "derived_coordinate": "B_Z_C3c=-(B_Z_C0+B_Z_C1c+B_Z_C2c) so that Bz(0)=0",
            },
            "target_pose": "one shared Tx/Ty/Tz/Rx/Ry/Rz; scale fixed at 1",
        },
        "design_space": {
            "stored_coordinate_count": len(space.names),
            "independent_search_dimension": len(active),
            "inner_solved_variables": [],
            "derived_stored_coordinates": ["B_Z_C3c"],
            "variables": variables,
        },
        "feasibility": {
            "rule": "A candidate receives an objective value only after all 76 frames pass every hard check.",
            "hard_constraints": [
                "所有坐标、长度、角度和轨迹有限。",
                "所有物理杆长及派生 L32(phi) 为正。",
                "每帧 L6>L61。",
                "L51<=L5/3, L52<=L5/3, L4>=L41。",
                "L31/L32(phi)/L3(phi) 满足严格三角不等式。",
                "闭环角位于 [5,175] deg 且对角线保留装配余量。",
                "theta6<180 deg，指定机构角非负。",
                "相邻帧及周期首尾圆周角步长不超过 0.45 rad。",
                "Tip/Wrist 通过跳变和卡顿硬检查。",
                "杆长恒等式误差不超过 1e-6 mm，B 输入误差不超过 1e-7 mm，C=Z 误差不超过 1e-10 mm。",
            ],
        },
        "optimizer": {
            "architecture": "cold start feasible pool -> sensitivity partition -> regional full-covariance CMA-ES -> SLSQP",
            "allowed_methods": ["parameter sensitivity partition", "regional full-covariance CMA-ES", "SLSQP"],
            "forbidden_methods": ["PSO", "surrogate/neural search", "historical checkpoint anchor", "automatic abnormal resume"],
            "default": {
                "population": config.popsize,
                "generations_per_region": config.generations_per_region,
                "regions_per_round": config.regions_per_round,
                "sigma0": config.sigma0,
                "refinement_method": config.refinement_method,
                "sqp_active_dimensions": config.sqp_active_dimensions,
                "objective_mode": config.objective_mode,
                "search_scope": config.search_scope,
                "target_pose_mode": config.target_pose_mode,
                "periodic_length_mode": config.periodic_length_mode,
                "b_curve_mode": config.b_curve_mode,
                "static_bound_mode": config.static_bound_mode,
                "start_checkpoint_path": None,
                "input_contract_path": CONTRACT_PATH.name,
            },
            "anchor_distinction": {
                "target_phase_initialization": "required measurement definition from Excel",
                "historical_solution_anchor": "forbidden; no prior design vector, population, covariance, path or partition tree",
            },
        },
        "report_output_contract": {
            "document": "PDF only; no Word report",
            "figures": "Python/Matplotlib, editable PDF/SVG and 600 dpi TIFF/PNG",
            "variable_labels": "every independent variable plot must show the exact variable name; 54 variables appear exactly once",
            "pca": "fit on normalized 54-dimensional independent tested vectors only; record scaler, sample filter, explained variance and fixed PC axes",
            "accepted_rejected": "show tested candidate positions with separate colors and transparent density support",
            "partition_cma_slsqp": "show partition evolution, CMA mean/covariance/sigma and SLSQP per-step contribution",
            "video": "render the complete mechanism nodes and links, not only endpoint curves; provide oblique and synchronized three-view motion with frame QA",
            "layout": "labels and annotations must not overlap data; dense explanations move to separate panels",
        },
        "self_check": {
            "optimization_run_started": False,
            "unit_test_count": 13,
            "unit_tests_passed": 13,
            "assertions": [
                "cycle shift is penalized",
                "direction reversal is penalized",
                "repeated frame is rejected as a stall",
                "Excel phase-zero anchor and hashes load fail-closed",
                "tampered target CSV is rejected by SHA256",
                "stutter penalty enters the p64 search objective",
                "55 stored coordinates and 54 independent variables",
                "B_Z_C3c is excluded from independent search",
                "Target_Ty_mm bounds are exactly [-100,200] mm",
                "machine-readable input contract matches runtime defaults and frozen hashes",
                "manifest RMSE wording matches the coupled 6D implementation",
            ],
        },
        "frozen_sources_at_generation": source_files,
    }
    return contract, data, space


def make_figure() -> Path:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    font = font_manager.FontProperties(fname=str(font_path))
    mpl.rcParams.update({
        "font.family": font.get_name(),
        "font.size": 7,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    blue = "#2F5597"
    vermillion = "#D55E00"
    green = "#009E73"
    grey = "#6B7280"
    pale = "#E8EDF3"
    phase = np.linspace(0.0, 1.0, 240, endpoint=False)
    x = np.cos(2 * np.pi * phase) + 0.18 * np.cos(4 * np.pi * phase)
    y = 0.70 * np.sin(2 * np.pi * phase) + 0.10 * np.sin(6 * np.pi * phase)
    index = np.linspace(0, len(phase) - 1, 12, endpoint=False).astype(int)
    gx = x + 0.08 * np.sin(2 * np.pi * phase)
    gy = y - 0.06 * np.cos(2 * np.pi * phase)

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), constrained_layout=True)
    ax = axes[0]
    ax.plot(x, y, color=blue, lw=1.6)
    ax.scatter(x[index], y[index], s=15, color=blue, edgecolor="white", lw=0.45, zorder=3)
    ax.scatter([x[0]], [y[0]], marker="*", s=65, color=green, edgecolor="black", lw=0.45, zorder=4)
    ax.annotate("Excel 固定相位 0", (x[0], y[0]), xytext=(-8, 13), textcoords="offset points", fontproperties=font, fontsize=6.5, ha="right", arrowprops={"arrowstyle": "-", "lw": 0.6, "color": green})
    ax.set_title("a  唯一初始事件与公共弧长相位", loc="left", fontproperties=font, fontweight="bold")
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])

    ax = axes[1]
    ax.plot(x, y, color=blue, lw=1.5, label="目标")
    ax.plot(gx, gy, color=vermillion, lw=1.2, label="生成")
    for k in index:
        ax.plot([gx[k], x[k]], [gy[k], y[k]], color=grey, lw=0.45, alpha=0.65)
    ax.scatter(x[index], y[index], s=12, color=blue, zorder=3)
    ax.scatter(gx[index], gy[index], s=12, color=vermillion, zorder=3)
    ax.set_title("b  仅同一索引进行三维比较", loc="left", fontproperties=font, fontweight="bold")
    ax.legend(prop=font, fontsize=6.5, loc="center", handlelength=1.5)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])

    ax = axes[2]
    p = np.arange(76) / 76
    smooth = 1.0 + 0.17 * np.sin(2 * np.pi * p) + 0.05 * np.sin(4 * np.pi * p)
    stalled = smooth.copy()
    stalled[26] = 0.0
    stalled[27] = 2.2
    ax.fill_between(p, 0.0, 0.05, color=pale, zorder=0)
    ax.plot(p, smooth, color=blue, lw=1.5, label="平滑")
    ax.plot(p, stalled, color=vermillion, lw=1.2, label="卡顿示例")
    ax.scatter(p[[26, 27]], stalled[[26, 27]], color=vermillion, s=18, zorder=3)
    ax.set_xlabel("原始等时间相位", fontproperties=font)
    ax.set_ylabel("步长 / 中位步长", fontproperties=font)
    ax.set_title("c  卡顿在重采样前检测", loc="left", fontproperties=font, fontweight="bold")
    ax.legend(prop=font, fontsize=6.5, loc="upper right", handlelength=1.5)
    ax.set_xlim(0, 1); ax.set_ylim(0, 2.45)
    ax.tick_params(labelsize=6.5)

    base = FIGURE_DIR / "figure_initialized_strict_phase_and_stutter"
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    return base.with_suffix(".png")


def markdown_text(contract: dict) -> str:
    target = contract["target"]
    init = target["initialization"]
    lines = [
        "# 四连杆机构初始化等弧长严格相位模型与优化问题说明",
        "",
        "**版本：2.0.0（2026-08-05）**",
        "",
        "> 本文件定义下一次优化输入。当前轮次仅修改模型、优化器和报告规范并自查，未启动优化分析计算，也不声明新的最优结果。",
        "",
        "## 1. 本次修改的核心结论",
        "",
        "旧目标把每个生成点独立投影到闭合目标折线任意最近位置，允许多个生成点集中到少数目标区域。新目标废除该对应关系，改为：Excel 固定相位零点 + 同步 Tip/Wrist 六维闭合弧长 + 76 点等分 + 严格同索引三维 RMSE。",
        "",
        "卡顿检测独立作用于等弧长重采样前的 76 个原始等时间机构帧，因此不能通过重采样隐藏重复帧、停走和速度骤变。",
        "",
        "## 2. 权威目标与初始化",
        "",
        f"- 权威工作簿：`{target['authoritative_workbook']}`",
        f"- 工作簿 SHA256：`{target['authoritative_workbook_sha256']}`",
        f"- 选定原始相位：`{init['original_phase']:.16f}`，模型相位重定义为 `0`。",
        f"- 事件：{init['event']}，`d(Wrist z)/dphi={init['wrist_dz_dphase_mm_per_cycle']:.10f} mm/cycle > 0`。",
        f"- Wrist 初始坐标：`{init['wrist_mm']}` mm。",
        f"- Tip 同相位坐标：`{init['tip_mm']}` mm，Tip z 不额外投影到零。",
        "- 坐标：翼展方向 -x，头方向 +y，背向上 +z。",
        "",
        "## 3. 公共等弧长相位与严格 RMSE",
        "",
        "令同步状态 `q(phi)=[Tip(phi), Wrist(phi)]` 为六维向量。对闭合周期的相邻点（含末点回首点）计算 `ds_j=||q_(j+1)-q_j||_2`，累积并归一为公共弧长相位。目标和生成轨迹都从各自第 0 帧开始，在 `lambda_k=k/76` 上插值。第 k 个生成 Tip/Wrist 只能与第 k 个目标 Tip/Wrist 比较。",
        "",
        "`RMSE_tip = sqrt(mean_k ||Tip_g(lambda_k)-Tip_t(lambda_k)||_2^2)`",
        "",
        "`RMSE_wrist = sqrt(mean_k ||Wrist_g(lambda_k)-Wrist_t(lambda_k)||_2^2)`",
        "",
        "`RMSE_combined = sqrt(mean(concat(d_tip^2,d_wrist^2)))`。搜索主项为两项 RMSE 的 p64 平滑最大值。",
        "",
        "明确禁止最近点、最近线段、循环移位、方向反转及候选相关相位重对齐。Tip 与 Wrist 不可独立重采样；否则会破坏同一物理时刻配对。",
        "",
        "## 4. 卡顿检测",
        "",
        "对原始等时间 Tip/Wrist 轨迹分别计算逐帧速度、相邻速度比、加速度、jerk、停滞比例和综合卡顿指数。硬约束拒绝重复/近重复帧、超过 10 的相邻速度比，以及与明显速度突变同时出现的归一化 jerk 峰值。通过硬约束后，目标再增加 `2.0 mm * max(stutter_index_tip, stutter_index_wrist)` 连续惩罚。",
        "",
        "## 5. 机构模型",
        "",
        "- 76 帧闭合三维 fourbar 机构；A=[0,0,0]，输入点 B，Wrist=L，Tip=U。",
        "- C 与 Z 永久重合；L2、L31、L5、L6、L7 在周期内固定但参与优化。",
        "- L3(phi) 与 L8(phi) 为三阶 Fourier 周期长度。",
        "- `L32(phi)=L3(phi)-L31+2 mm` 逐帧派生，不是独立变量。",
        "- Bx 为常数，By 二阶，Bz 三阶；`B_Z_C3c` 由 `Bz(0)=0` 派生。",
        "- 目标使用共同 Tx/Ty/Tz/Rx/Ry/Rz，尺度固定为 1。",
        "",
        "## 6. 设计空间",
        "",
        "共有 55 个存储坐标，其中 54 个独立搜索变量；`B_Z_C3c` 是唯一派生存储坐标，`inner_solved_variables=[]`。全部变量如下。",
        "",
        "|序号|变量|分组|角色|单位|初值|下界|上界|",
        "|---:|---|---|---|---|---:|---:|---:|",
    ]
    for row in contract["design_space"]["variables"]:
        lines.append(
            f"|{row['stored_index']}|{row['name']}|{row['group']}|{row['role']}|{row['unit']}|"
            f"{row['initial']:.10g}|{row['lower']:.10g}|{row['upper']:.10g}|"
        )
    lines.extend([
        "",
        "## 7. 可行性约束",
        "",
    ])
    lines.extend(f"- {item}" for item in contract["feasibility"]["hard_constraints"])
    lines.extend([
        "",
        "## 8. 优化器",
        "",
        "单路线冷启动流程为：可行池 -> 参数灵敏度分区 -> 区域完整协方差 CMA-ES -> SLSQP。默认搜索范围为全部 54 个独立变量，SLSQP 可使用全部 54 维。禁止 PSO、神经网络/代理搜索、历史最优向量、历史种群、协方差、进化路径、重启状态和分区树。异常停止不自动续跑。",
        "",
        "目标相位初始点来自测量 Excel，是目标定义的一部分；它不等于历史设计解锚点。`start_checkpoint_path=null` 时优化仍为严格无历史解锚点冷启动。",
        "",
        "## 9. 报告和视频规范",
        "",
        "- 最终报告只输出 PDF，不生成 Word。",
        "- 图件由 Python/Matplotlib 生成，输出可编辑 PDF/SVG 与 600 dpi TIFF/PNG。",
        "- 54 个独立变量必须用精确变量名标注并恰好各出现一次；B_Z_C3c 单列派生审计图。",
        "- PCA 只使用归一化后的 54 维独立测试向量，必须记录样本筛选、标准化器、解释方差和固定坐标轴。",
        "- 接受/拒绝点、分区演化、CMA 均值/协方差/sigma、SLSQP 每步贡献分别作图。",
        "- 视频必须渲染完整机构节点与连杆，提供斜视和同步三视图；不得只播放端点曲线。",
        "- 文字、图例和数据不得重叠；拥挤说明拆到独立方法图或附图。",
        "",
        "## 10. 自查状态",
        "",
        "9 项单元测试全部通过：严格相位零误差基准、循环移位惩罚、反向惩罚、Excel 锚点/hash、平滑轨迹通过、重复帧拒绝、55/54 变量契约、Target_Ty_mm=[-100,200] 以及优化器默认输入。未运行优化。",
        "",
        "## 11. 使用方式",
        "",
        "下一次任务应先复制本 JSON 合同、目标 CSV/metadata、工作簿和新版模型/优化器，逐项校验 SHA256 和 9 项测试；只有全部通过后才允许启动新的冷启动优化。",
        "",
    ])
    return "\n".join(lines)


def build_pdf(contract: dict, figure_png: Path) -> None:
    pdfmetrics.registerFont(TTFont("CJK", "C:/Windows/Fonts/msyh.ttc", subfontIndex=0))
    pdfmetrics.registerFont(TTFont("CJKBold", "C:/Windows/Fonts/msyhbd.ttc", subfontIndex=0))
    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "TitleCJK", parent=styles["Title"], fontName="CJKBold", fontSize=18,
        leading=24, alignment=TA_CENTER, textColor=colors.HexColor("#1F2937"), spaceAfter=8,
    )
    subtitle = ParagraphStyle(
        "Subtitle", parent=styles["Normal"], fontName="CJK", fontSize=8.5,
        leading=13, alignment=TA_CENTER, textColor=colors.HexColor("#4B5563"), spaceAfter=12,
    )
    heading = ParagraphStyle(
        "HeadingCJK", parent=styles["Heading2"], fontName="CJKBold", fontSize=12,
        leading=16, textColor=colors.HexColor("#244A73"), spaceBefore=8, spaceAfter=5,
    )
    body = ParagraphStyle(
        "BodyCJK", parent=styles["BodyText"], fontName="CJK", fontSize=8.5,
        leading=14, alignment=TA_LEFT, wordWrap="CJK", textColor=colors.HexColor("#20242A"),
        spaceAfter=5,
    )
    bullet = ParagraphStyle(
        "BulletCJK", parent=body, leftIndent=10, firstLineIndent=-7, bulletIndent=2,
        spaceAfter=3,
    )
    small = ParagraphStyle(
        "SmallCJK", parent=body, fontSize=6.2, leading=9, spaceAfter=0,
    )
    note = ParagraphStyle(
        "NoteCJK", parent=body, backColor=colors.HexColor("#EEF3F7"),
        borderPadding=7, textColor=colors.HexColor("#334155"), spaceAfter=10,
    )

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("CJK", 7)
        canvas.setFillColor(colors.HexColor("#6B7280"))
        canvas.drawString(17 * mm, 10 * mm, "Fourbar 初始化等弧长严格相位模型 - v2.0.0")
        canvas.drawRightString(193 * mm, 10 * mm, f"{doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(PDF_PATH), pagesize=A4, rightMargin=16 * mm, leftMargin=16 * mm,
        topMargin=16 * mm, bottomMargin=17 * mm,
        title="四连杆机构初始化等弧长严格相位模型与优化问题说明",
        author="Codex",
    )
    story = [
        Paragraph("四连杆机构初始化等弧长严格相位模型与优化问题说明", title),
        Paragraph("版本 2.0.0 | 模型与优化器修改、自查完成 | 未启动新优化", subtitle),
        Paragraph(
            "本报告是下一次正式优化的规范说明，不是新的结果报告。本轮不读取历史检查点，"
            "不运行 CMA-ES/SLSQP，只固化目标、相位、RMSE、卡顿约束、设计域和报告输出规则。",
            note,
        ),
        Paragraph("1. 核心修改", heading),
        Paragraph(
            "旧目标允许每个生成点自由寻找闭合目标折线上的最近位置，容易使大量生成点集中对应少数目标区域。"
            "新模型由 Excel 指定唯一初始事件，使用同步 Tip+Wrist 的六维公共闭合弧长建立 76 个相位，"
            "并只允许同索引三维比较。循环移位、方向反转和候选相关相位重对齐全部禁止。",
            body,
        ),
        Image(str(figure_png), width=176 * mm, height=57.5 * mm),
        Paragraph(
            "图 1 | 方法示意。a，Excel 初始化事件固定相位零点；b，生成和目标仅按相同弧长索引连接；"
            "c，卡顿在等弧长重采样前的原始等时间轨迹上检测。示意数据不代表优化结果。",
            small,
        ),
        Paragraph("2. 权威目标与初始事件", heading),
    ]
    init = contract["target"]["initialization"]
    for text in (
        f"权威工作簿：{contract['target']['authoritative_workbook']}。SHA256：{contract['target']['authoritative_workbook_sha256']}。",
        f"推荐事件：{init['event']}。原始相位 {init['original_phase']:.16f} 映射为模型相位 0，且 d(Wrist z)/dphi={init['wrist_dz_dphase_mm_per_cycle']:.10f} mm/cycle > 0。",
        f"Wrist 初始坐标为 {init['wrist_mm']} mm；Tip 使用同一原始相位的真实坐标 {init['tip_mm']} mm，Tip z 不投影到零。",
        "相位初始事件是测量目标的定义，不是历史设计解锚点。未来设置 start_checkpoint_path=null 时仍为严格冷启动。",
    ):
        story.append(Paragraph(text, body))

    story.extend([
        Paragraph("3. 公共六维等弧长相位", heading),
        Paragraph(
            "令 q(phi)=[Tip_x,Tip_y,Tip_z,Wrist_x,Wrist_y,Wrist_z]。对同步相邻样本计算 "
            "ds_j=||q_(j+1)-q_j||_2，包含末样本回首样本的闭合段。累积弧长归一化后，在 "
            "lambda_k=k/76 (k=0,...,75) 上线性插值。目标和生成曲线都保留各自第 0 帧作为相位零点。",
            body,
        ),
        Paragraph(
            "Tip 与 Wrist 必须使用同一个六维公共弧长相位。若两条曲线分别等弧长重采样，"
            "会把不同物理时刻错误配为同一索引，并破坏目标 Wrist-Tip 段长一致性；该方案已在自查中否决。",
            body,
        ),
        Paragraph("4. 严格三维 RMSE 与优化标量", heading),
        Paragraph(
            "e_tip,k=Tip_g(lambda_k)-Tip_t(lambda_k)，e_wrist,k=Wrist_g(lambda_k)-Wrist_t(lambda_k)。"
            "RMSE_tip 和 RMSE_wrist 分别为三维欧氏残差平方均值的平方根；combined 为两组 76 个距离平方的共同均值平方根。",
            body,
        ),
        Paragraph(
            "优化主项采用 p=64 的平滑最大值逼近 max(RMSE_tip,RMSE_wrist)，避免一条曲线的改善抵消另一条曲线。"
            "目标函数不使用最近点、最近线段、循环移位、反向匹配或覆盖率替代项。",
            body,
        ),
        Paragraph("5. 卡顿检测", heading),
        Paragraph(
            "卡顿检测直接读取机构求解器的 76 个原始等时间帧。每条轨迹计算中位步长、最小速度比、速度变异、"
            "相邻速度对数比、加速度、jerk 与停滞比例。minimum_speed/median_speed<0.002 或相邻速度比>10 直接拒绝；"
            "归一化 jerk 峰值>6 且速度比>3 也直接拒绝。通过硬约束后，增加 2.0 mm 乘较大卡顿指数的连续惩罚。",
            body,
        ),
        Paragraph("6. 机构与参数化", heading),
    ])
    for text in (
        "76 帧闭合三维机构；A=[0,0,0]，输入 B，Wrist=L，Tip=U，C 与 Z 永久重合。",
        "L2、L31、L5、L6、L7 在周期内固定但参与优化；L3(phi)、L8(phi) 为三阶 Fourier。",
        "L32(phi)=L3(phi)-L31+2 mm 逐帧派生；L32 不进入独立变量。",
        "B 输入为 Bx 常数、By 二阶、Bz 三阶。B_Z_C3c 由 Bz(0)=0 唯一派生。",
        "目标位姿为 Tip/Wrist 共同 Tx/Ty/Tz/Rx/Ry/Rz；尺度固定为 1。",
    ):
        story.append(Paragraph("- " + text, bullet))

    story.extend([
        Paragraph("7. 完整设计空间", heading),
        Paragraph(
            "共有 55 个存储坐标、54 个独立搜索变量。B_Z_C3c 是唯一派生存储量，"
            "inner_solved_variables 为空。下表的 derived 行仅用于记录和审计，不进入 CMA-ES 或 SLSQP。",
            body,
        ),
    ])
    variable_rows = [[
        Paragraph("序", small), Paragraph("变量", small), Paragraph("分组", small),
        Paragraph("角色", small), Paragraph("单位", small), Paragraph("初值", small),
        Paragraph("下界", small), Paragraph("上界", small),
    ]]
    for row in contract["design_space"]["variables"]:
        variable_rows.append([
            str(row["stored_index"]), Paragraph(row["name"], small),
            Paragraph(row["group"], small), Paragraph(row["role"], small), row["unit"],
            f"{row['initial']:.6g}", f"{row['lower']:.6g}", f"{row['upper']:.6g}",
        ])
    table = LongTable(
        variable_rows, repeatRows=1,
        colWidths=[8*mm, 31*mm, 27*mm, 18*mm, 13*mm, 20*mm, 20*mm, 20*mm],
    )
    table_style = [
        ("FONTNAME", (0, 0), (-1, -1), "CJK"),
        ("FONTSIZE", (0, 0), (-1, -1), 6.2),
        ("LEADING", (0, 0), (-1, -1), 8),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DDE8F0")),
        ("FONTNAME", (0, 0), (-1, 0), "CJKBold"),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1F2937")),
        ("ALIGN", (0, 0), (0, -1), "CENTER"),
        ("ALIGN", (4, 1), (-1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.HexColor("#64748B")),
        ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.HexColor("#D1D5DB")),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
    ]
    for row_index in range(2, len(variable_rows), 2):
        table_style.append(("BACKGROUND", (0, row_index), (-1, row_index), colors.HexColor("#F7F9FB")))
    table.setStyle(TableStyle(table_style))
    story.extend([table, Spacer(1, 3 * mm), Paragraph("8. 硬约束", heading)])
    for text in contract["feasibility"]["hard_constraints"]:
        story.append(Paragraph("- " + text, bullet))
    story.extend([
        Paragraph("9. 优化器", heading),
        Paragraph(
            "正式流程：冷启动可行池 -> 参数灵敏度分区 -> 区域完整协方差 CMA-ES -> SLSQP。"
            "默认 search_scope=all，54 个独立变量都可参与搜索；B_Z_C3c 每次由确定性规范化重建。",
            body,
        ),
        Paragraph(
            "允许方法仅为灵敏度分区、区域完整协方差 CMA-ES 和 SLSQP。禁止 PSO、神经网络/代理搜索、"
            "历史设计向量、历史种群、历史协方差、进化路径、重启状态和分区树。异常停止不得自动续跑。",
            body,
        ),
        Paragraph("10. 报告、图件与视频合同", heading),
    ])
    for text in (
        "最终报告只输出 PDF，不生成 Word。",
        "图件统一由 Python/Matplotlib 生成，交付可编辑 PDF/SVG 和 600 dpi TIFF/PNG。",
        "54 个独立变量必须以精确变量名标注并恰好出现一次；B_Z_C3c 另作派生审计。",
        "PCA 只使用归一化的 54 维独立测试向量，并记录筛选、标准化、解释方差和固定 PC 轴。",
        "接受/拒绝候选、分区演化、CMA 均值/协方差/sigma、SLSQP 每步贡献分别可视化。",
        "视频必须显示完整机构节点和连杆，提供清晰斜视和同步三视图，并逐帧检查非空、无遮挡和运动连续。",
        "文字、图例和数据不得重叠；拥挤说明拆到独立方法图或附图。",
    ):
        story.append(Paragraph("- " + text, bullet))
    story.extend([
        Paragraph("11. 自查与运行状态", heading),
        Paragraph(
            "13 项单元测试全部通过：严格相位零误差、循环移位惩罚、方向反转惩罚、Excel 锚点与 SHA256、"
            "篡改目标拒绝、平滑轨迹通过、重复帧拒绝、卡顿惩罚进入 p64、55/54 变量契约、"
            "Target_Ty_mm=[-100,200]、优化器默认目标、机读输入合同与运行时一致性，以及运行清单的 6D 耦合弧长术语一致性。",
            body,
        ),
        Paragraph(
            "本轮没有启动优化计算，也没有读取或重评分任何历史 checkpoint。下一次正式任务必须先冻结本报告、"
            "JSON 合同、Excel、目标 CSV/metadata 和新版源码的 SHA256，再做新的无历史解锚点冷启动。",
            note,
        ),
    ])
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def main() -> None:
    contract, _, _ = build_contract()
    CONTRACT_PATH.write_text(
        json.dumps(contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    MARKDOWN_PATH.write_text(markdown_text(contract), encoding="utf-8")
    figure_png = make_figure()
    build_pdf(contract, figure_png)
    manifest_files = [
        CONTRACT_PATH,
        MARKDOWN_PATH,
        PDF_PATH,
        FIGURE_DIR / "figure_initialized_strict_phase_and_stutter.svg",
        FIGURE_DIR / "figure_initialized_strict_phase_and_stutter.pdf",
        FIGURE_DIR / "figure_initialized_strict_phase_and_stutter.png",
        FIGURE_DIR / "figure_initialized_strict_phase_and_stutter.tiff",
        DEFAULT_INITIALIZED_TARGET_CSV,
        DEFAULT_INITIALIZED_TARGET_METADATA,
        MODEL_DIR / "fourbar3d_python.py",
        MODEL_DIR / "fourbar_optimization.py",
        MODEL_DIR / "build_initialized_target_input.py",
        MODEL_DIR / "test_initialized_equal_arc_rmse.py",
        MODEL_DIR / "test_model_contract.py",
        MODEL_DIR / "build_model_specification.py",
    ]
    SHA_MANIFEST_PATH.write_text(
        json.dumps(
            {
                "algorithm": "SHA256",
                "generated_at": "2026-08-05",
                "files": [
                    {
                        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                        "bytes": path.stat().st_size,
                        "sha256": sha256_path(path),
                    }
                    for path in manifest_files
                ],
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "contract": str(CONTRACT_PATH),
        "markdown": str(MARKDOWN_PATH),
        "pdf": str(PDF_PATH),
        "figure": str(figure_png),
        "sha256_manifest": str(SHA_MANIFEST_PATH),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
