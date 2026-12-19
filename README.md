# mandel-ray

用 `doc/mandel-exray.pdf` 中的 Newton 迭代算法计算 Mandelbrot 集外射线上的点，并在原算法
结果的基础上用论文 Exercise 1 的方法进一步修正精度，输出 CSV。

## 构建

```sh
cmake -S . -B build
cmake --build build
```

也可以直接编译：

```sh
g++ -std=c++17 -O2 -Wall -Wextra src/mandel_ray.cpp -o mandel-ray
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
  输出的是原始 Newton 结果（使用了 `--no-refine`，或修正因双精度限制被跳过）。
  `residual` 是实际采用的方法在最终点处的残差：`refined=1` 时为
  `|q_c^k(c) + c/(2q_c^k(c)) - t|`，`refined=0` 时为 `|q_c^k(c) - t|`。

  `residual` 只作为诊断信息：两种 Newton 迭代的收敛判据使用的都是步长。当 `k` 较大且
  `(q_c^k)'(c)` 很大时，参数 `c` 已经达到 `double` 精度极限后，残差仍可能因误差放大
  而变得很大；这不表示参数点没有收敛。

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
其余几何量、Newton 迭代和输出均使用 C++ 的 `double`。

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
`double` 已经无法表示所需参数偏移时，修正可能无法继续计算；此时程序在标准错误输出
一条警告，并改用该点的原始 Newton 结果继续，CSV 中对应行的 `refined=0`。

## 说明

- PDF 中从 `c_0 = R exp(2*pi*i*theta)` 开始，但只输出
  `m = 1, ..., D*S` 的 Newton 结果，因此 `c_0` 不写入 CSV。
- 默认参数 `R = 100, D = 20, S = 4` 输出 80 个点。需要更长的射线或更平滑的折线时，
  增大 `D` 或 `S`；`R` 越大，论文中 `q_c^k(c) ≈ Phi(c)` 的近似越好，但同深度下
  最内侧的 `r` 也会更大。
- 对抛物线参数对应的射线（例如 `1/3` 射线落向 `-3/4`），参数 `c` 随深度的收敛
  可能很慢，这是算法和抛物分支的性质；增大 `D` 仍会逐步逼近落点。
- 深度很大时 `R^(1/2^D)` 在 `double` 下会舍入为 `1`，这属于双精度表示的限制。
- 对落点附近轨道排斥性很强的射线（例如 `1/2` 射线落向 `-2`），深度很大时
  `q_c^k(c)` 对 `c` 极其敏感，`double` 可能无法再表示所需的参数偏移。此时程序可能报告
  Newton 未收敛；精度修正也可能会被跳过并回退到原始结果。默认深度 `D = 20` 不受影响。
  `residual` 列也会随误差放大而变大。
- 内置点数上限为 `D * S <= 10,000,000`。
