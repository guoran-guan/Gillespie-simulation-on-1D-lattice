#!/usr/bin/env python
# coding: utf-8

# import

# In[ ]:


import numpy as np
import csv
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.ndimage import gaussian_filter1d
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import imageio.v2 as imageio


# resample

# In[ ]:


def resample_profiles(input_csv, T_max, dt_resample=0.1, output_csv="resampled.csv"):

    t_new = np.arange(0, T_max + dt_resample/2, dt_resample)  # include T_max tolerantly
    n_new = len(t_new)
    idx = 0

    # 1. Count total rows for progress bar
    with open(input_csv, "r", newline="") as f:
        total_lines = sum(1 for _ in f) - 1   # minus header
    # Avoid division by zero
    total_lines = max(1, total_lines)

    with open(input_csv, "r", newline="") as fin, open(output_csv, "w", newline="") as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)

        header = next(reader)              # read header from input
        writer.writerow(header)            # write same header to output

        # Read first data row to initialize
        try:
            first_row = next(reader)
        except StopIteration:
            # empty input (no data rows)
            return output_csv

        t_first = float(first_row[0])
        lattice_first = np.array(first_row[1:], dtype=int)

        # If some t_new are <= t_first, fill them with the first lattice
        while idx < n_new and t_new[idx] <= t_first:
            writer.writerow([f"{t_new[idx]:.6f}"] + lattice_first.tolist())
            idx += 1

        last_lattice = lattice_first.copy()
        last_time = t_first

        # tqdm bar
        pbar = tqdm(total=total_lines, desc="Resampling CSV", unit="rows")

        # Process remaining input rows
        for row in reader:
            t = float(row[0])
            lattice = np.array(row[1:], dtype=int)

            # For all resample times up to current t, use last_lattice (most recent past frame)
            while idx < n_new and t_new[idx] <= t:
                writer.writerow([f"{t_new[idx]:.6f}"] + last_lattice.tolist())
                idx += 1

            # update last seen frame to current
            last_time = t
            last_lattice = lattice

            pbar.update(1)

            if idx >= n_new:
                break

        # If we exhausted input rows but still have t_new remaining, fill with last_lattice
        while idx < n_new:
            writer.writerow([f"{t_new[idx]:.6f}"] + last_lattice.tolist())
            idx += 1

        pbar.close()

    return output_csv


# gaussian filtration

# In[ ]:


def precompute_green_csv(
    input_csv,
    output_csv,
    sigma=6.0,
    window_size=17,
    criti=8,
    boost_factor=4
):
    half_window = window_size // 2

    # 统计行数用于进度条
    with open(input_csv, "r") as f:
        total_lines = sum(1 for _ in f) - 1  # 减去 header

    with open(input_csv, "r") as fin, open(output_csv, "w", newline="") as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)

        header = next(reader)  # time, site0,...siteN
        N = len(header) - 1

        # 写出新的 header (保留 time 列)
        writer.writerow([header[0]] + header[1:])

        pbar = tqdm(total=total_lines, desc="Processing gaussian filtration")
        for row in reader:
            t = float(row[0])
            y = np.array(row[1:], dtype=float)

            # smooth
            smoothed = gaussian_filter1d(y, sigma=sigma)

            # compute green_y
            green_y = np.zeros_like(smoothed)
            for i in range(N):
                start = max(0, i - half_window)
                end   = min(N, i + half_window + 1)
                window = y[start:end]
                if np.sum(window) >= criti:
                    green_y[start:end] = boost_factor * smoothed[start:end]

            # 写入：time + green_y
            writer.writerow([f"{t:.6f}"] + green_y.tolist())

            pbar.update(1)
        pbar.close()

    print(f"Done! Saved to {output_csv}")


# kymo

# In[ ]:


def make_kymograph_from_csv(input_csv, output_png):
    # ---------- 第一次扫描：获取 M, N ----------
    with open(input_csv, "r") as f:
        reader = csv.reader(f)
        header = next(reader)

        # header: ["time", "site0", "site1", ...]
        N = len(header) - 1          # lattice size
        M = sum(1 for _ in reader)    # number of rows

    # ---------- 预分配 ----------
    kymo = np.zeros((M, N), dtype=float)

    # ---------- 第二次扫描：读取数据 ----------
    with open(input_csv, "r") as f:
        reader = csv.reader(f)
        next(reader)  # skip header

        for i, row in enumerate(tqdm(reader, total=M, desc="Building kymograph")):
            # 跳过 time 列
            vals = row[1:1+N]
            kymo[i] = np.array(vals, dtype=float)

    # ---------- 自动色域 ----------
    vmin = np.nanmin(kymo)
    vmax = np.nanmax(kymo)
    if vmax == vmin:
        vmax = vmin + 1e-9

    # ---------- 画图 ----------
    fig, ax = plt.subplots(figsize=(6, 4), dpi=200)
    canvas = FigureCanvas(fig)

    im = ax.imshow(
        kymo,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        vmin=vmin, vmax=vmax
    )

    ax.set_xlabel("Site index")
    ax.set_ylabel("Frame index")
    ax.set_title("Kymograph")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    canvas.draw()
    fig.savefig(output_png, bbox_inches="tight")
    plt.close(fig)

    print(f"Kymograph saved → {output_png}")


# video

# In[ ]:


def make_video_from_precomputed(
    resampled_csv,   # time, occ0, occ1, ...
    green_csv,       # time, g0, g1, ...
    output_mp4,
    fps=300,
    figsize=(12,6),
    dpi=120,
    ylim=(0,5),
    vline_color="C0",
    line_color="green",
    line_lw=2.5
):
    # 确定 N 和帧数 M
    with open(resampled_csv, "r") as f:
        r = csv.reader(f)
        header = next(r)
        first = next(r)
        N = len(first) - 1

    def count_rows(path):
        with open(path, "r") as f:
            return sum(1 for _ in f) - 1

    M_res = count_rows(resampled_csv)
    M_green = count_rows(green_csv)
    if M_res != M_green:
        raise ValueError(f"行数不匹配：resampled={M_res}, green={M_green}")
    M = M_res

    # 初始化 figure（一次）
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    canvas = FigureCanvas(fig)
    x = np.arange(N)

    # 预建 artists
    line_green, = ax.plot(x, np.zeros(N), color=line_color, linewidth=line_lw)
    bar_lines = None

    ax.set_xlim(0, N)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Site index")
    ax.set_ylabel("Intensity / Occupancy")
    title = ax.set_title("Time = 0")

    writer = imageio.get_writer(output_mp4, fps=fps)

    # 同步逐行读取两个 CSV，逐帧写入 video（流式、无内存膨胀）
    with open(resampled_csv, "r") as fres, open(green_csv, "r") as fgre:
        r_res = csv.reader(fres)
        r_gre = csv.reader(fgre)
        next(r_res); next(r_gre)  # skip headers

        for _ in tqdm(range(M), desc="Writing frames"):
            row_res = next(r_res)
            row_gre = next(r_gre)

            # parse both assuming time + N values
            t = float(row_res[0])
            occ = np.array(row_res[1:1+N], dtype=float)  # 0/1 occupancy
            green_vals = np.array(row_gre[1:1+N], dtype=float)

            # update artists
            line_green.set_ydata(green_vals)

            # 更新竖线：移除旧的，画新的（简单可靠）
            if bar_lines is not None:
                try:
                    bar_lines.remove()
                except Exception:
                    pass
            bar_x = np.where(occ >= 0.5)[0]
            if bar_x.size > 0:
                bar_lines = ax.bar(bar_x, 1.0, width=1.0, color=vline_color, alpha=0.9, align='edge')
            else:
                bar_lines = ax.vlines([], [], [], colors=vline_color, linewidth=1.0, alpha=0)

            title.set_text(f"Time = {t:.2f}")

            # render -> RGB frame
            canvas.draw()
            buf = canvas.buffer_rgba()
            frame = np.asarray(buf, dtype=np.uint8)[:, :, :3]   # (H, W, 3)

            writer.append_data(frame)

    writer.close()
    plt.close(fig)
    print(f"Saved video → {output_mp4}")

