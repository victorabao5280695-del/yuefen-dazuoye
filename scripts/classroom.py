"""Offline classroom demonstration of the 22-word Figure 4 experiment."""
import calendar
import csv
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from src.geometry import factor, measure, project

ROOT = Path(__file__).resolve().parents[1]
MONTHS = [w.lower() for w in calendar.month_name[1:]]
SAMPLES = {"季节词": "seasonal.csv", "数词（种子 42）": "numbers42.csv"}


def analyze(path, dim, ablate):
    if not 2 <= dim <= 22:
        raise ValueError("嵌入维度须为 2 至 22 的整数")
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))
    if len(rows) != 23 or any(len(row) != 23 for row in rows):
        raise ValueError("需要含行列词名的 22×22 矩阵 CSV")
    labels = rows[0][1:]
    if (labels[:12] != MONTHS or len(set(labels)) != 22 or "" in labels
            or labels != [row[0] for row in rows[1:]]):
        raise ValueError("行列词名须一致、唯一，前十二项按日历顺序排列")
    matrix = np.array([row[1:] for row in rows[1:]], dtype=float)
    if not (np.isfinite(matrix).all() and np.max(abs(matrix)) <= 2
            and np.array_equal(matrix, matrix.T)):
        raise ValueError("M* 须有限、对称且位于 [−2, 2]")
    if ablate:
        matrix[:12, :12] = 0
    embedding, _ = factor(matrix, dim)
    xy, gram = project(embedding[:12])
    return labels, matrix, xy, gram, measure(xy, gram)


class Demo:
    def __init__(self, root):
        root.title("月份能从季节词中排出顺序吗？")
        self.path = tk.StringVar()
        self.dim = tk.StringVar(value="22")
        self.ablate = tk.BooleanVar(value=True)
        self.status = tk.StringVar()
        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")
        self.sample = ttk.Combobox(bar, values=list(SAMPLES), state="readonly", width=18)
        self.sample.current(0)
        self.sample.pack(side="left")
        self.sample.bind("<<ComboboxSelected>>", self.select)
        ttk.Button(bar, text="选择 CSV", command=self.browse).pack(side="left")
        ttk.Label(bar, text="  嵌入维度").pack(side="left")
        ttk.Entry(bar, textvariable=self.dim, width=5).pack(side="left")
        ttk.Checkbutton(bar, text="删除月份间关联", variable=self.ablate).pack(side="left")
        ttk.Button(bar, text="重新计算", command=self.run).pack(side="left")
        self.export_button = ttk.Button(bar, text="导出坐标与指标", command=self.export)
        self.export_button.pack(side="left")
        ttk.Label(root, textvariable=self.path).pack(anchor="w", padx=10)
        self.figure = Figure(figsize=(10, 4), layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, master=root)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        ttk.Label(root, textvariable=self.status, padding=8).pack(anchor="w")
        self.records = []
        self.select()

    def select(self, event=None):
        self.path.set(str(ROOT / "classroom" / SAMPLES[self.sample.get()]))
        self.run()

    def browse(self):
        path = filedialog.askopenfilename(initialdir=ROOT / "classroom", filetypes=[("CSV", "*.csv")])
        if path:
            self.sample.set("")
            self.path.set(path)
            self.run()

    def run(self):
        try:
            dim = int(self.dim.get())
            labels, matrix, xy, gram, score = analyze(self.path.get(), dim, self.ablate.get())
        except (ValueError, OSError, csv.Error) as error:
            self.status.set(f"输入错误，请检查 CSV 和维度（2 至 22）。{error}")
            self.records.clear()
            self.export_button.state(["disabled"])
            self.figure.clear()
            self.canvas.draw()
            return
        self.figure.clear()
        a, b, c = self.figure.subplots(1, 3)
        for ax, data, names, title in [(a, matrix, labels, "Input M*"), (c, gram, MONTHS, "Centered Gram")]:
            limit = 2 if ax is a else max(abs(data).max(), 1e-12)
            im = ax.imshow(data, cmap="RdBu_r", vmin=-limit, vmax=limit)
            ax.set_title(title)
            ax.set_xticks(range(len(names)), [n[:3] for n in names], rotation=90, fontsize=6)
            ax.set_yticks(range(len(names)), [n[:3] for n in names], fontsize=6)
            self.figure.colorbar(im, ax=ax, shrink=.65)
        b.scatter(*xy.T, s=18)
        for point, name in zip(xy, MONTHS):
            b.annotate(name[:3], point, fontsize=8, xytext=(2, 3), textcoords="offset points")
        b.margins(.2)
        b.set(xlabel="PC1", ylabel="PC2", title="Month positions", aspect="equal")
        self.canvas.draw()
        self.records = [dict(input=Path(self.path.get()).name, dim=dim, ablated=int(self.ablate.get()),
                             month=name, pc1=x, pc2=y, **score) for name, (x,y) in zip(MONTHS, xy)]
        self.export_button.state(["!disabled"])
        self.status.set(f"本次结果  ·  {dim} 维  ·  正确邻边 {score['adjacent_edges']}/12  ·  日历接近度 ρ = {score['rho_nearness']:.3f}")

    def export(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="month-results.csv")
        if path:
            try:
                with open(path, "w", newline="", encoding="utf-8-sig") as file:
                    writer = csv.DictWriter(file, fieldnames=self.records[0])
                    writer.writeheader()
                    writer.writerows(self.records)
            except OSError as error:
                self.status.set(f"写入失败：{error}")
                return
            self.status.set(f"已导出上一次计算的 12 行月份坐标、参数和指标：{path}")


if __name__ == "__main__":
    root = tk.Tk()
    Demo(root)
    root.mainloop()
