# mandel-ray

用 `doc/mandel-exray.pdf` 中的 Newton 迭代算法计算 Mandelbrot 集外射线上的点，并在原算法
结果的基础上用论文 Exercise 1 的方法进一步修正精度，输出 CSV。仓库同时提供 `double`
版本 `mandel-ray`、MPFR 任意精度版本 `mandel-ray-mpfr`，以及用 FLTK 编写的轨迹查看器
`mandel-ray-view`。

## 构建

```sh
cmake -S . -B build
cmake --build build
```

`mandel-ray-mpfr` 需要 MPFR 和 GMP 的开发文件（例如 Debian/Ubuntu 上的
`libmpfr-dev`、`libgmp-dev`）。CMake 找不到 `mpfr.h`、`gmp.h`、`libmpfr` 或
`libgmp` 时会报错。

`mandel-ray-view` 需要 FLTK 1.3 和 X11 开发文件（例如 Debian/Ubuntu 上的
`libfltk1.3-dev libx11-dev libxext-dev libxft-dev libxinerama-dev libxcursor-dev
libxrender-dev libxfixes-dev libfontconfig1-dev`）。CMake 找不到 FLTK 时会跳过查看器
并继续构建两个射线工具；可以用 `-DFLTK_ROOT=<prefix>` 或 `FLTK_ROOT` 环境变量指定
FLTK 前缀，也可以用 `-DMANDEL_RAY_BUILD_VIEWER=OFF` 显式关闭查看器。查看器同样链接
MPFR 和 GMP，因此也需要上文列出的 MPFR/GMP 开发文件。

查看器在配置时还会自动寻找 `nvcc` 和 CUDA runtime：找到时编译 CUDA 逃逸算法后端，
并在运行时检测到可用 NVIDIA 显卡后使用它；否则自动使用多线程 CPU 实现。可以用
`-DMANDEL_RAY_ENABLE_CUDA=OFF` 禁用 CUDA 探测。CUDA 默认以兼容性优先的 PTX 方式编译，
需要针对具体显卡优化时可传入 `-DCMAKE_CUDA_ARCHITECTURES=86`（把 `86` 换成目标架构）。

也可以直接编译：

```sh
g++ -std=c++17 -O2 -Wall -Wextra src/mandel_ray.cpp -o mandel-ray
g++ -std=c++17 -O2 -Wall -Wextra src/mandel_ray_mpfr.cpp -o mandel-ray-mpfr -lmpfr -lgmp
```

## 用法

```sh
./build/mandel-ray [选项] p/q
```

角度必须是分数 `p/q`，程序按模 1 归一化并约分。例如 `1/3`、`2/6`、`-1/3` 都合法；
`1/3` 和 `2/6` 会得到同一个文件 `1_3.csv`。

常用选项：

| 选项 | 含义 | 默认值 |
| --- | --- | --- |
| `-R, --radius R` | 外半径 `R`，要求 `R > 1` | `100` |
| `-D, --depth D` | 深度 `D`，即径向子区间数 | `20` |
| `-S, --sharpness S` | 每个子区间的点数（sharpness） | `4` |
| `-L, --max-iterations N` | 每个点 Newton 迭代的最大次数 | `50` |
| `-t, --tolerance T` | Newton 步长相对收敛阈值 | `1e-15` |
| `-o, --output-dir DIR` | CSV 输出目录，不存在时自动创建 | `.` |
| `--refine` | 在原始 Newton 结果上执行 Exercise 1 精度修正（默认开启） | 开启 |
| `--no-refine` | 跳过精度修正，只输出原始 Newton 结果 | |
| `-h, --help` | 显示帮助 | |

示例：

```sh
./build/mandel-ray 1/3
./build/mandel-ray -R 100 -D 24 -S 8 1/5
./build/mandel-ray --output-dir out 2/3
./build/mandel-ray --no-refine 1/3
```

程序成功时会在标准输出打印输出文件路径；默认输出目录为 `.` 时，例如：

```text
./1_3.csv
```

## MPFR 任意精度版本

可执行文件名为 `mandel-ray-mpfr`，使用 MPFR 完成全部实数运算，使用 GMP 整数完成角度的
归一化和精确相位计算。命令行接口与 `mandel-ray` 基本一致：

```sh
./build/mandel-ray-mpfr [选项] p/q
```

除 `-R`、`-D`、`-S`、`-L`、`-t`、`-o`、`--refine`、`--no-refine` 外，新增：

| 选项 | 含义 | 默认值 |
| --- | --- | --- |
| `-P, --precision BITS` | MPFR 尾数精度（二进制位） | `256` |

- `p` 和 `q` 可以是任意大的十进制整数，例如分子或分母超过 64 位也可以。角度仍按模 1
  归一化并约分，CSV 文件名仍为约分后的 `p_q.csv`。
- `-t` 的默认值随精度变化：未显式指定时为 `2^-(P-16)`，即保留 16 个保护位。
- CSV 中的实数按约 `ceil(P * log10(2)) + 2` 个有效十进制数字输出，使用科学计数法或
  普通十进制表示。精度越高，输出字符串越长。
- 其余几何量、Newton 迭代和 Exercise 1 修正都在 MPFR 中完成；相位 `2^k * p/q` 用
  GMP 整数精确计算，不会累积三角函数或浮点相位误差。
- 默认输出目录也是 `.`，因此如果同时保留了 double 版的结果，请用 `-o` 指定不同目录，
  避免同名 CSV 互相覆盖。

示例：

```sh
./build/mandel-ray-mpfr 1/3
./build/mandel-ray-mpfr -P 512 -D 100 -o out-mpfr 1/2
./build/mandel-ray-mpfr -P 256 --no-refine 1/3
./build/mandel-ray-mpfr -P 128 -t 1e-30 -o out-mpfr 1/4
```

MPFR 版可以继续计算双精度版在较大深度下因舍入而无法计算的射线，但并不意味着完全
没有限制：若要稳定计算到深度 `D`，MPFR 精度通常应明显大于 `D` 加所需的有效精度位数。
例如默认的 256 位精度可以计算 `1/2` 射线到 `D = 100`，但这不是理论保证；可以通过
`-P` 提高精度。精度提高后运行时间和内存占用也会增加。

## 轨迹查看器

`mandel-ray-view` 是可选的 FLTK 图形程序：

```sh
./build/mandel-ray-view [--] <csv-file-or-directory> [...]
```

每个参数可以是 CSV 文件或目录。目录只扫描直接子级中的 `*.csv` 文件（不递归），并按
路径排序；每个 CSV 当作一条轨迹。CSV 表头需含 `re`、`im` 两列，或备用 `x`、`y`
两列；列名大小写不敏感，支持 BOM、引号字段和 CRLF。缺少文件、无法解析的文件或不合法
的行会在标准错误输出警告并被跳过；如果没有任何有效轨迹，程序以非零状态退出。

```sh
./build/mandel-ray-view 1_3.csv
./build/mandel-ray-view output
./build/mandel-ray-view 1_2.csv output/1_3.csv
```

![轨迹查看器示例](doc/mandel-ray-view.png)

按 `C` 后的相对坐标视图（左上角显示所选终点坐标）：

![按 C 后的相对坐标视图](doc/mandel-ray-view-origin.png)

启动时视图覆盖实轴和虚轴上的 `[-3, 3]` 范围，坐标轴等比例显示；窗口较宽时实轴方向会
多显示一些范围。操作：

| 操作 | 作用 |
| --- | --- |
| 鼠标左键拖动 | 平移视图 |
| 鼠标滚轮 | 以光标位置为中心缩放 |
| 方向键 | 平移视图 |
| `C` | 以离当前视图中心最近的轨迹终点为新原点 |
| `F5` | 在当前视图重新计算 M 集图像 |
| `M` | 显示/隐藏 M 集图像 |
| `R`、`Home` 或左键双击 | 适配全部轨迹 |
| `L` | 显示/隐藏图例 |
| `+` / `-` | 以视图中心缩放 |
| `Q` / `Esc` | 退出 |

窗口中以方块标出每条轨迹的起点、圆点标出终点；右上角图例显示文件名和颜色，底部状态栏
显示当前光标位置的世界坐标。按 `C` 后，程序选择终点离当前视图中心最近的那条轨迹，
把它的终点作为原点：先按原始十进制文本用 MPFR 计算每个点的 `坐标 - 新原点`，再把结果
转为 `double` 用于显示；视图中心移到新原点，坐标轴和状态栏坐标随之变为相对坐标，左上角
面板显示所选终点的完整精度坐标和轨迹文件名。未按 `C` 时，查看器内部仍用 `double` 保存
和绘制坐标，因此读取 MPFR CSV 时会把其中的长小数舍入到 `double` 精度用于显示。

当前视图内可见的轨迹点少于 5 个时，程序会给可见的轨迹点加上小圆点标记（起点和终点
本来就以方块和圆点标出），并在绘图区底部提示 `No more detail available`。标记和提示
会在缩放、平移或按 `C` 后自动更新。

### M 集背景

查看器会在轨迹后方用逃逸时间算法绘制 Mandelbrot 集（默认显示，可用 `M` 隐藏）。迭代
从 `z = 0` 开始，`|z| > 2` 即视为逃逸；在迭代上限内没有逃逸的像素属于 M 集内部，固定
为黑色。逃逸像素按连续逃逸深度染成灰色：用当前可见图像中逃逸深度的最小值和最大值作为
黑、白两端，中间做对数压缩，使靠近集合边界的高逃逸深度区域仍能分辨出层次。若当前视图
没有逃逸像素则全黑；若所有逃逸像素深度相同则显示为白色。迭代上限随缩放比例自动增加
（256 到 4096）。

图像只在启动、按下 `F5` 或按 `C` 改变坐标原点时重新计算。鼠标滚轮、拖动、方向键、
`+` / `-`、`R` 适配以及窗口缩放都只对已缓存的 M 集图像做缩放和平移，不会重新计算，
因此放大到新区域后需要按 `F5` 才会得到该区域的清晰 M 集细节。按 `F5` 后状态栏右侧
会显示本次计算使用的后端（`CUDA` 或 `CPU`）、迭代上限和耗时。CUDA 版本在运行时若
找不到可用显卡或调用失败，会自动回退到 CPU。

## 输出

- 文件名由约分后的角度生成：`p/q` 写成 `p_q.csv`，例如 `1/3` → `1_3.csv`。
- 输出点按论文中的顺序排列：从靠近 `R` 的外侧开始，向 Mandelbrot 集方向逐点计算，
  共 `D * S` 个点（论文中的 `m = 1, ..., D*S`）。
- CSV 列：

  `angle,p,q,m,k,j,r,re,im,newton_iterations,refine_iterations,refined,residual`

  其中 `angle` 是归一化分数，`p`、`q` 是约分后的分子分母；`m` 是点序号，
  `k` 是层级，`j` 是层内序号，`r` 是径向参数；`re`、`im` 是参数 `c` 的实部和虚部；
  `newton_iterations` 是原始 Newton 求解的迭代次数；`refine_iterations` 是 Exercise 1
  精度修正的迭代次数；`refined` 为 `1` 表示该点成功执行了精度修正，为 `0` 表示该点
  输出的是原始 Newton 结果（使用了 `--no-refine`，或修正因当前精度限制被跳过）。
  `residual` 是实际采用的方法在最终点处的残差：`refined=1` 时为
  `|q_c^k(c) + c/(2q_c^k(c)) - t|`，`refined=0` 时为 `|q_c^k(c) - t|`。

  `residual` 只作为诊断信息：两种 Newton 迭代的收敛判据使用的都是步长。当 `k` 较大且
  `(q_c^k)'(c)` 很大时，参数 `c` 已经达到当前版本的浮点精度极限后，残差仍可能因
  误差放大而变得很大；这不表示参数点没有收敛。

每次计算先写入临时文件 `p_q.csv.tmp`，全部成功后再重命名为最终文件；出错时不会留下
半成品 CSV。

## 算法摘要

论文中角度为 `theta`、径向参数为 `r` 时，取

```text
m = (k - 1) S + j,   1 <= j <= S
r_m = R^(1 / 2^(m/S))
t_m = r_m^(2^k) exp(2*pi*i * theta * 2^k)
    = R^(2^(1 - j/S)) exp(2*pi*i * theta * 2^k)
```

并对 `m = 1, ..., D*S` 依次用 `c_{m-1}` 作为初值，对

```text
P_k(c) = q_c^k(c) - t_m
q_c(z) = z^2 + c
```

做 Newton 迭代：

```text
N(c) = c - (q_c^k(c) - t_m) / (q_c^k)'(c)
```

初值为 `c_0 = R exp(2*pi*i*theta)`。实现中从 `C_0 = c, D_0 = 1` 出发，重复 `k` 次

```text
D_{i+1} = 2 D_i C_i + 1
C_{i+1} = C_i^2 + c
```

得到 `C_k = q_c^k(c)`、`D_k = (q_c^k)'(c)`。

注意：PDF 中该递推印作 `C_1 = c, D_1 = 1`，但按 `P_k(c)=q_c^k(c)-t` 的定义，
这个下标需要平移一位；否则实际解的是 `q_c^{k-1}(c)=t`。本实现使用
`C_0 = c, D_0 = 1`，与论文的数学定义一致。

角度使用精确的整数运算计算 `2^k theta mod 1`，避免大 `k` 时的相位累积误差。
`mandel-ray` 的其余几何量、Newton 迭代和输出使用 C++ 的 `double`；
`mandel-ray-mpfr` 则使用 MPFR（角度相位使用 GMP 整数）。

### Exercise 1 精度修正

原始算法解的是 `q_c^k(c) = t_m`。论文 Exercise 1 指出，为减小 Böttcher 坐标近似的
误差，可以在得到原始解 `c_m` 之后继续解更精确的方程

```text
F(c) = C + c / (2 C) - t_m = 0,    C = q_c^k(c).
```

这里利用了 `Phi_c(z) = z + c/(2z) + O(1/z^3)`。记 `D = (q_c^k)'(c)`，相应的 Newton
映射为

```text
N_ref(c) = c - (2 C^3 - 2 t_m C^2 + c C) / (2 C^2 D + C - c D).
```

程序把原始 Newton 求得的 `c_m` 作为 `N_ref` 的初值，迭代到步长满足同一个收敛阈值为止。
与只解 `q_c^k(c)=t_m` 相比，这个方程把 Böttcher 坐标近似从 `O(1/C)` 提高到
`O(1/C^3)`（`C` 较大时精度更高）。`C_k` 和 `D_k` 仍由上面的 `C_0=c, D_0=1` 递推计算。

精度修正默认开启；使用 `--no-refine` 可以跳过它，以便和原始结果比较。在 `k` 极大、
当前精度已经无法表示所需参数偏移时，修正可能无法继续计算；此时程序在标准错误输出
一条警告，并改用该点的原始 Newton 结果继续，CSV 中对应行的 `refined=0`。double 版
的警告前缀为 `mandel-ray:`，MPFR 版为 `mandel-ray-mpfr:`。

## 说明

- PDF 中从 `c_0 = R exp(2*pi*i*theta)` 开始，但只输出
  `m = 1, ..., D*S` 的 Newton 结果，因此 `c_0` 不写入 CSV。
- 默认参数 `R = 100, D = 20, S = 4` 输出 80 个点。需要更长的射线或更平滑的折线时，
  增大 `D` 或 `S`；`R` 越大，论文中 `q_c^k(c) ≈ Phi(c)` 的近似越好，但同深度下
  最内侧的 `r` 也会更大。
- 对抛物线参数对应的射线（例如 `1/3` 射线落向 `-3/4`），参数 `c` 随深度的收敛
  可能很慢，这是算法和抛物分支的性质；增大 `D` 仍会逐步逼近落点。
- 深度很大时 `R^(1/2^D)` 在 `double` 下会舍入为 `1`，这属于双精度表示的限制；
  MPFR 版可以继续分辨，直到所选精度和 `R` 的范围限制生效。
- 对落点附近轨道排斥性很强的射线（例如 `1/2` 射线落向 `-2`），深度很大时
  `q_c^k(c)` 对 `c` 极其敏感，`double` 可能无法再表示所需的参数偏移。此时程序可能报告
  Newton 未收敛；精度修正也可能会被跳过并回退到原始结果。默认深度 `D = 20` 不受影响。
  `residual` 列也会随误差放大而变大。MPFR 版在更高精度下可以继续推进深度，但当
  `D` 接近所用二进制的精度位数时，同样会遇到表示极限。
- 内置点数上限为 `D * S <= 10,000,000`。
