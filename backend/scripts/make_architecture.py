"""绘制系统四层架构图，输出到 docs/figures/architecture.png。"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
FIG_PATH = ROOT / "docs" / "figures" / "architecture.png"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

TEXT = "#1F2937"
MUTED = "#5B6472"
BORDER = "#374151"
ACCENT = "#2F4B6E"
CONNECTOR = "#7A8697"

BANDS = [
    {
        "name": "展示层",
        "en": "PRESENTATION",
        "y": 56.6,
        "h": 17.8,
        "fill": "#F1F0F7",
    },
    {
        "name": "服务层",
        "en": "SERVICE",
        "y": 40.8,
        "h": 12.8,
        "fill": "#F7F3EA",
    },
    {
        "name": "算法层",
        "en": "ALGORITHM",
        "y": 24.8,
        "h": 13.0,
        "fill": "#EFF5EE",
    },
    {
        "name": "数据层",
        "en": "DATA",
        "y": 9.0,
        "h": 12.8,
        "fill": "#EEF4F9",
    },
]


def draw_box(ax, x, y, w, h, title, detail="", title_size=10.8, detail_size=8.6):
    """绘制一个浅底深框的圆角矩形，可带标题与说明。"""
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.6",
            facecolor="white",
            edgecolor="#55657A",
            linewidth=1.0,
            zorder=3,
        )
    )
    cx = x + w / 2
    if detail:
        ax.text(
            cx,
            y + h * 0.62,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=TEXT,
            zorder=4,
        )
        ax.text(
            cx,
            y + h * 0.31,
            detail,
            ha="center",
            va="center",
            fontsize=detail_size,
            color=MUTED,
            linespacing=1.35,
            zorder=4,
        )
    else:
        ax.text(
            cx,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=TEXT,
            zorder=4,
        )


def draw_arrow(ax, start, end, linewidth=1.3, scale=12, color=ACCENT, zorder=5):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=scale,
            linewidth=linewidth,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=zorder,
        )
    )


def main() -> None:
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(10.4, 8.0), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 80)
    ax.set_aspect("equal")
    ax.set_axis_off()

    ax.text(
        52,
        77.6,
        "区域短期电力负荷预测系统架构",
        ha="center",
        va="center",
        fontsize=16.5,
        fontweight="bold",
        color=TEXT,
    )

    # 四层背景与层名
    for band in BANDS:
        y, h = band["y"], band["h"]
        ax.add_patch(
            FancyBboxPatch(
                (3, y),
                98,
                h,
                boxstyle="round,pad=0,rounding_size=1.2",
                facecolor=band["fill"],
                edgecolor=BORDER,
                linewidth=1.2,
                zorder=1,
            )
        )
        ax.plot(
            [18, 18],
            [y + 1.2, y + h - 1.2],
            color="#B0B7C3",
            linewidth=0.9,
            zorder=2,
        )
        ax.text(
            10.5,
            y + h / 2 + 1.1,
            band["name"],
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color=TEXT,
            zorder=2,
        )
        ax.text(
            10.5,
            y + h / 2 - 1.5,
            band["en"],
            ha="center",
            va="center",
            fontsize=7.4,
            color=MUTED,
            zorder=2,
        )

    # 展示层：技术栈 + 四个页面
    draw_box(
        ax,
        19.5,
        65.2,
        80.0,
        7.7,
        "React 19 + Ant Design 6 + ECharts 6",
        "TypeScript · Vite 8",
        title_size=12.5,
        detail_size=8.8,
    )

    page_x = [19.5, 40.1, 60.7, 81.3]
    page_w = 18.2
    page_centers = [x + page_w / 2 for x in page_x]
    for x, title, detail in zip(
        page_x,
        ["数据概览", "预测演示", "模型对比", "实验记录"],
        ["统计 · 曲线 · 标注", "24 点预测 · 误差", "指标 · 分时误差", "特征消融 · 结果"],
    ):
        draw_box(
            ax,
            x,
            58.0,
            page_w,
            5.5,
            title,
            detail,
            title_size=10.2,
            detail_size=7.8,
        )

    # 展示层内部连接线
    ax.plot([59.5, 59.5], [65.2, 64.3], color=CONNECTOR, linewidth=0.9, zorder=2.5)
    ax.plot(
        [page_centers[0], page_centers[-1]],
        [64.3, 64.3],
        color=CONNECTOR,
        linewidth=0.9,
        zorder=2.5,
    )
    for cx in page_centers:
        ax.plot([cx, cx], [64.3, 63.5], color=CONNECTOR, linewidth=0.9, zorder=2.5)

    # 服务层：FastAPI 向外提供只读结果与在线推理两类能力
    draw_box(
        ax,
        19.5,
        43.3,
        23.0,
        8.0,
        "FastAPI",
        "REST API · 端口 8000",
        title_size=11.2,
    )
    draw_box(
        ax,
        48.0,
        47.7,
        51.5,
        3.6,
        "只读结果（统计 / 对比 / 消融）",
        title_size=10.4,
    )
    draw_box(
        ax,
        48.0,
        43.3,
        51.5,
        3.6,
        "在线推理（LSTM / XGBoost · 24 点）",
        title_size=10.4,
    )
    draw_arrow(ax, (42.5, 49.5), (48.0, 49.5), scale=11)
    draw_arrow(ax, (42.5, 45.1), (48.0, 45.1), scale=11)

    # 算法层
    draw_box(
        ax,
        19.5,
        27.1,
        35.5,
        8.4,
        "离线训练",
        "LSTM · XGBoost · Prophet\n逐日滚动回测",
        title_size=11.2,
    )
    draw_box(
        ax,
        60.0,
        27.1,
        39.5,
        8.4,
        "模型文件 + 结果 JSON",
        "权重 · 特征列 · 标准化参数\n指标 · 回测预测",
        title_size=11.2,
    )
    draw_arrow(ax, (55.0, 31.3), (60.0, 31.3))

    # 数据层
    draw_box(
        ax,
        19.5,
        11.5,
        24.5,
        8.0,
        "原始 CSV",
        "小时级负荷（MW）",
        title_size=11.0,
    )
    draw_box(
        ax,
        48.0,
        11.5,
        24.5,
        8.0,
        "数据清洗",
        "缺失值 · 异常点",
        title_size=11.0,
    )
    draw_box(
        ax,
        76.5,
        11.5,
        23.0,
        8.0,
        "特征表",
        "Parquet 特征集",
        title_size=11.0,
    )
    draw_arrow(ax, (44.0, 15.5), (48.0, 15.5))
    draw_arrow(ax, (72.5, 15.5), (76.5, 15.5))

    # 层间数据流
    flows = [
        (22.1, 24.5, "特征表"),
        (37.9, 40.5, "模型文件 / 结果 JSON"),
        (53.8, 56.3, "REST / JSON 响应"),
    ]
    for y0, y1, label in flows:
        draw_arrow(
            ax,
            (59.5, y0),
            (59.5, y1),
            linewidth=1.9,
            scale=17,
            zorder=6,
        )
        ax.text(
            61.4,
            (y0 + y1) / 2,
            label,
            ha="left",
            va="center",
            fontsize=8.2,
            color="#4B5563",
            zorder=6,
        )

    fig.savefig(FIG_PATH, dpi=200, facecolor="white")
    plt.close(fig)

    size_kb = FIG_PATH.stat().st_size / 1024
    print(f"wrote {FIG_PATH} ({size_kb:.1f} KiB)")


if __name__ == "__main__":
    main()
