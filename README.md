# mandel-ray

用 `doc/mandel-exray.pdf` 中的 Newton 迭代算法计算 Mandelbrot 集外射线上的点，并在原算法
结果的基础上用论文 Exercise 1 的方法进一步修正精度，输出 CSV。仓库同时提供 `double`
版本 `mandel-ray`、MPFR 任意精度版本 `mandel-ray-mpfr`、无理数（代数数）角度版本
`mandel-ray-irrational`、MPFR 任意精度落点计算工具
`mandel-ray-landpoint`、组合角度工具 `mandel-ray-angles`、用 FLTK 编写的轨迹查看器
`mandel-ray-view`、由关键帧序列生成 M 集 GIF 动图或 MP4 视频的命令行工具
`mandel-ray-anim`，以及基于 GMP 的任意精度二进制小数/拼接工具 `binfrac`。

## 构建

```sh
cmake -S . -B build
cmake --build build
```

`mandel-ray-angles` 需要 GMP 和 GMP 的 C++ 绑定（`gmp.h`、`gmpxx.h`、`libgmp`、
`libgmpxx`）；`mandel-ray-mpfr`、`mandel-ray-irrational`、`mandel-ray-landpoint` 和
`mandel-ray-anim` 和 `binfrac` 还需要 MPFR
（例如 Debian/Ubuntu 上的 `libmpfr-dev`、`libgmp-dev`）。CMake 找不到 `mpfr.h`、
`gmp.h`、`gmpxx.h`、`libmpfr`、`libgmp` 或 `libgmpxx` 时会报错。

`mandel-ray-view` 需要 FLTK 1.3 和 X11 开发文件（例如 Debian/Ubuntu 上的
`libfltk1.3-dev libx11-dev libxext-dev libxft-dev libxinerama-dev libxcursor-dev
libxrender-dev libxfixes-dev libfontconfig1-dev`）。CMake 找不到 FLTK 时会跳过查看器
并继续构建其他工具（包括不依赖 FLTK 的 `mandel-ray-anim`）；可以用
`-DFLTK_ROOT=<prefix>` 或 `FLTK_ROOT` 环境变量指定 FLTK 前缀，也可以用
`-DMANDEL_RAY_BUILD_VIEWER=OFF` 显式关闭查看器。查看器同样链接
MPFR 和 GMP，因此也需要上文列出的 MPFR/GMP 开发文件。

查看器和 `mandel-ray-anim` 在配置时还会自动寻找 `nvcc` 和 CUDA runtime：找到时编译
CUDA 逃逸算法后端，并在运行时检测到可用 NVIDIA 显卡后使用它；否则自动使用多线程 CPU
实现。可以用 `-DMANDEL_RAY_ENABLE_CUDA=OFF` 禁用 CUDA 探测。CUDA 默认以兼容性优先的
PTX 方式编译，需要针对具体显卡优化时可传入 `-DCMAKE_CUDA_ARCHITECTURES=86`
（把 `86` 换成目标架构）。

也可以直接编译：

```sh
g++ -std=c++17 -O2 -Wall -Wextra src/mandel_ray.cpp -o mandel-ray
g++ -std=c++17 -O2 -Wall -Wextra src/mandel_ray_mpfr.cpp -o mandel-ray-mpfr -lmpfr -lgmp
g++ -std=c++17 -O2 -Wall -Wextra src/mandel_ray_irrational.cpp -o mandel-ray-irrational -lmpfr -lgmp
g++ -std=c++17 -O2 -Wall -Wextra src/mandel_ray_landpoint.cpp -o mandel-ray-landpoint -lmpfr -lgmp
g++ -std=c++17 -O2 -Wall -Wextra src/mandel_ray_angles.cpp -o mandel-ray-angles -lgmpxx -lgmp
g++ -std=c++17 -O2 -Wall -Wextra src/binfrac.cpp -o binfrac -lgmpxx -lgmp
g++ -std=c++17 -O2 -Wall -Wextra src/mandel_ray_anim.cpp src/mandelbrot_render.cpp -o mandel-ray-anim -lmpfr -lgmp -pthread
```

## 二进制小数与拼接工具（binfrac）

`binfrac` 使用 GMP 的 `mpz_class` 完成所有整数运算，输入中的分子、分母和拼接阶数
`n` 可以是任意大的十进制整数。它支持以下调用形式：

```sh
./build/binfrac <X/Y>                       # 分数 -> 二进制小数
./build/binfrac <.A^B|.A|.^A|^A>            # 二进制小数 -> 最简分数
./build/binfrac MSS<n> .^A .^B              # MSS 拼接
./build/binfrac F<n> .^A .^B                # F 拼接
./build/binfrac Finf .^A .^B                # F 拼接的 n -> inf 极限
./build/binfrac L+ .^A .^B .^C .^D          # 左拼接
./build/binfrac R+ .^A .^B .^C .^D          # 右拼接
```

记号 `.A^B` 表示二进制小数 `0.A B B B...`，其中 `A` 为预周期、`B` 为循环节；
省略 `^B` 的 `.A` 表示有限二进制小数，纯循环 `.^B` 可以省略点写成 `^B`。
`0` 写作 `.^0`，`1` 写作 `.^1`。操作数 `.^A`、`.^B`、`.^C`、`.^D` 必须非空。

示例：

```text
$ ./build/binfrac 3/7
binary: .^011
$ ./build/binfrac .^011
fraction: 3/7
$ ./build/binfrac MSS2 .^0 .^1
binary: .^0110, .^1001
fraction: 2/5, 3/5
$ ./build/binfrac F3 .^0 .^1
binary: .^0111, .^1000
fraction: 7/15, 8/15
$ ./build/binfrac Finf .^01 .^10
binary: .01^10, .10^01
fraction: 5/12, 7/12
$ ./build/binfrac L+ .^0 .^1 .^01 .^10
binary: .^010, .^101
fraction: 2/7, 5/7
$ ./build/binfrac R+ .^0 .^1 .^01 .^10
binary: .^001, .^110
fraction: 1/7, 6/7
```

- 分数转二进制时输出最短预周期和最短循环节；分母只含因子 2 时输出有限形式
  `.A`；`0` 和 `1` 按约定分别输出 `.^0`、`.^1`。
- 二进制转分数时，`.A`、`.A^B`、`.^B` 和 `^B` 都接受，输出总是约分后的最简分数
   `p/q`，包括 `0/1` 和 `1/1`。
- 拼接操作数只接受纯循环形式 `.^A`。拼接按输入字符串原样进行，不会先把循环节约简为
  最短周期；输出二进制串保留规则得到的拼接形式，输出分数则总是约分后的结果。
- `Finf` 是 `F<n>` 在 `n -> inf` 时的极限：`F<n>` 的两个循环节分别为 `A` 后接 `n`
  个 `B`、`B` 后接 `n` 个 `A`，所以 `Finf(.^A, .^B) = (.A^B, .B^A)`。例如
  `Finf(.^0, .^1) = (.0^1, .1^0) = (1/2, 1/2)`，这里 `.0^1` 与 `.1^0` 都是
  值为 `1/2` 的非最短表示，输出保留极限公式中的形式。
- `L+` 的规则为 `(.^A, .^B) L+ (.^C, .^D) = (.^AD, .^BC)`；`R+` 的规则为
  `(.^A, .^B) R+ (.^C, .^D) = (.^AC, .^BD)`。
- 单个输出二进制串上限为 `64 Mi` 位，超过时会报错，避免误输入导致内存耗尽。
- 出错时错误信息写到标准错误，程序返回非零状态；`--help` 显示用法。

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

## 无理数（代数数）角度版本

可执行文件名为 `mandel-ray-irrational`，它把外角度从有理数推广到代数数：角度来自整系数
多项式

```text
P(x) = a_n x^n + a_{n-1} x^{n-1} + ... + a_1 x + a_0
```

的一个根。输入系数时按从高次幂到低次幂的顺序给出：

```sh
./build/mandel-ray-irrational [选项] a_n a_{n-1} ... a_0
./build/mandel-ray-irrational [选项] --poly "a_n ... a_0"
```

例如 `1 1 -1` 表示 `x^2+x-1`，`1 0 -2` 表示 `x^2-2`，`3 -1` 表示 `3x-1`。
系数可以是任意大的十进制整数，也可以带正负号。

程序先在复数域中求多项式的一个根 `z`，然后按 `--root-part` 取 `z` 的实部或虚部，
模 1 约化到 `[0,1)` 后作为外角度 `theta`；随后使用与 `mandel-ray-mpfr` 相同的算法
计算外射线。外射线迭代内部的起点始终是论文中的
`c_0 = R*exp(2*pi*i*theta)`，`-c/--initial` 不会改变它，也不参与外射线的 Newton 迭代。

### 多项式求根与初值

| 选项 | 含义 | 默认值 |
| --- | --- | --- |
| `-c, --initial V` | 对多项式做 Newton 求根时使用的复初值 `z_0` | 自动选择 |
| `--root-part PART` | 用根的实部还是虚部作为角度：`re` 或 `im` | `re` |
| `--root-index N` | 直接选择第 `N` 个不同的实根（从 0 开始、按数值递增），不使用 Newton 求根 | 不使用 |

`--initial` 的初值可以是复数，支持 `a+bi`、`a-bi`、`bi`、`i`、`-i`、实数以及
`a,b` 两种分量写法，例如：

```sh
./build/mandel-ray-irrational -c "1+2i" 1 1 -1
./build/mandel-ray-irrational -c "0.5-0.25i" 1 0 -2
./build/mandel-ray-irrational -c i --root-part im 1 1 1
```

给定初值后，程序在 MPFR 中用复 Newton 迭代求解 `P(z)=0`。求得的根可以是复数；例如
`x^2+x+1` 的根是 `-1/2 ± sqrt(3)/2 i`，用 `-c i --root-part im` 可以得到角度
`sqrt(3)/2 ≈ 0.8660254`，用 `--root-part re` 则得到 `-1/2` 模 1 后的 `0.5`。
初值只影响选到哪个根；不同的初值可能收敛到不同的根。

未指定 `--initial` 时，程序自动选择根：

- 若多项式在 `[0,1)` 内恰有一个实根（根 1 与根 0 都给出角度 0），使用该实根；
- 否则若在 `[0,1)` 内没有根且恰有一个大于 1 的实根，使用该实根并模 1；
- 若只有一个实根但它在 `[0,1]` 之外，也使用它并模 1；
- 若上述规则不能唯一确定一个实根（例如区间内有多个根，或没有实根），程序从固定
  初值列表 `0, 1, -1, i, -i, 1+i, ...` 依次尝试复 Newton 迭代，使用第一个收敛的根。

实根隔离使用 GMP 有理数上的 Sturm 序列与精确二分；复根使用 MPFR 复 Newton 迭代。
`--root-index N` 与 `--initial` 互斥；`N` 按所有不同实根从小到大编号。多项式有重根时
程序先取无平方因子部分，只保留不同的根。根按照 `--root-part` 取出的实部或虚部再模 1
约化为 `[0,1)` 中的角度。

### 输出

| 选项 | 含义 | 默认值 |
| --- | --- | --- |
| `--part PART` | 外射线点输出分量：`re`、`im` 或 `both` | `both` |

其余 `-P`、`-R`、`-D`、`-S`、`-L`、`-t`、`-o`、`--refine`、`--no-refine` 选项与
`mandel-ray-mpfr` 含义相同；`-t` 的默认值同样是 `2^-(P-16)`。CSV 表头例如默认的
`both` 为：

`poly,theta,m,k,j,r,re,im,newton_iterations,refine_iterations,refined,residual`

其中 `poly` 是空格分隔的输入系数，`theta` 是最终使用的角度（取自根的实部或虚部并
模 1）的高精度十进制近似；其余列与 `mandel-ray-mpfr` 相同。`--part re` 或
`--part im` 时只写出对应的一个分量列。

输出文件名格式为 `poly_<系数>_<root-tag>_<part>.csv`，其中 `root-tag` 用于区分根的
选择方式：`--initial` 时为 `seed` 加初值文本的短哈希，`--root-index` 或自动
选到实根时为 `r<N>`，自动回退到复 Newton 时为 `auto`。程序成功时会在标准输出打印
最终文件路径。

```sh
./build/mandel-ray-irrational -P 256 -o out-irr 1 1 -1
# out-irr/poly_1_1_-1_r1_both.csv

./build/mandel-ray-irrational -P 512 --root-part im -c i \
    -o out-irr 1 1 1
# theta = sqrt(3)/2，文件名由程序打印

./build/mandel-ray-irrational -P 256 -c "0.5+0.5i" -o out-irr 1 0 -2
```

## 落点计算工具

`mandel-ray-landpoint` 读取外射线轨迹 CSV，计算该外射线的落点（landing point），并用
MPFR 任意精度写出 `<p>_<q>_landpoin.csv`。每个输入轨迹文件与一个输出文件一一对应。

```sh
./build/mandel-ray-landpoint [选项] <轨迹.csv | 目录> [...]
```

每个参数可以是轨迹 CSV 文件或目录。目录只扫描直接子级中的 `*.csv` 文件（不递归）；
以 `_landpoin.csv` 或 `_landpoint.csv` 结尾的文件会被识别为落点文件并跳过，不会被
重复当作轨迹输入。角度优先取自 CSV 的 `angle` 列，其次 `p`、`q` 列；如果都没有，则
从文件名 `p_q.csv` 解析。轨迹最后若干行的 `re`/`im` 用作初值。输出默认写在输入轨迹
所在目录，也可以用 `-o` 统一指定。

| 选项 | 含义 | 默认值 |
| --- | --- | --- |
| `-P, --precision BITS` | MPFR 尾数精度（二进制位） | `256` |
| `-L, --max-iterations N` | Newton 最大迭代次数 | `100` |
| `-t, --tolerance T` | Newton 步长收敛阈值 | `2^-(P-16)` |
| `-o, --output-dir DIR` | 输出目录 | 输入轨迹所在目录 |
| `-h, --help` | 显示帮助 | |

示例：

```sh
./build/mandel-ray-landpoint -o out output/1_3.csv
./build/mandel-ray-landpoint -P 512 -o out-mpfr output
./build/mandel-ray-landpoint output/1_2.csv
```

输出 CSV 的表头为：

`angle,p,q,type,angle_preperiod,angle_period,cycle_period,re,im,newton_iterations,residual`

其中 `angle`、`p`、`q` 是归一化并约分后的角度；`type` 为 `parabolic`（周期角，即 `q`
为奇数）或 `misiurewicz`（预周期角，即 `q` 为偶数）；`angle_preperiod`、`angle_period`
是角度在倍增映射下的预周期和最终周期；`cycle_period` 是落点参数对应的临界轨道或
抛物/中性周期的周期；`re`、`im` 是落点参数 `c`；`newton_iterations` 和 `residual` 是
最后一次 Newton 迭代的步数和残差。数值按与 `mandel-ray-mpfr` 相同的十进制位数输出。

计算使用角度的精确组合信息选择正确的代数根：

- **周期角（`q` 为奇数）**：角度在倍增下的周期为 `n = ord_q(2)`。落点是周期 `n` 的
  双曲分量的根，具有周期 `d`（`d | n`）的中性周期，其乘子 `ζ` 是单位根。实现先由
  kneading 序列和角度的内部地址（internal address）确定 `d` 与 `ζ`，再解方程组
  `f_c^d(z) = z`、`(f_c^d)'(z) = ζ`。初值的 `c` 来自轨迹末端及其 Aitken 外推，`z`
  通过对动力射线做逆迭代得到；Newton 使用带回溯的线搜索，并检查最终 `z` 的精确周期
  为 `d`。
- **预周期角（`q` 为偶数）**：写 `q = 2^s q_0`（`q_0` 为奇数），角度的预周期为 `s`，
  最终周期为 `n = ord_{q_0}(2)`。落点是 Misiurewicz 参数，临界点 `0` 的预周期为
  `s + 1`；临界轨道的最终周期 `d` 由角度的 kneading 序列的周期部分确定（`d` 可能
  整除 `n`，例如 `5/12` 的落点为周期 1 的临界轨道）。实现解方程
  `f_c^{s+1+d}(0) = f_c^{s+1}(0)`，并检查临界轨道的精确预周期和精确最终周期。

多个代数根都通过从轨迹末端出发的 Newton 收敛、精确轨道校验以及到轨迹末端的距离来
选取；代数和组合信息不会随便选取一个周期点。内置组合周期上限为 1024，预周期加周期
上限为 100000。若输入轨迹太短或末端离落点太远，导致 Newton 无法收敛或无法校验出
正确的精确轨道，程序会在标准错误输出报告该文件并跳过它；此时可以用更深的轨迹重试。
如果同一输出目录内多个输入轨迹对应相同角度，输出文件名会冲突；先处理的文件会成功，
后续冲突文件会被报告并跳过。

## 同一落点的所有外射线角度（mandel-ray-angles）

`mandel-ray-angles` 完全使用组合信息计算：输入一个精确有理外角度 `p/q`，输出所有与它
落在 Mandelbrot 集边界同一点的参数射线角度，按从小到大每行一个（角度按模 1 记，范围
`[0,1)`）。它不做数值射线追踪，也不依赖浮点误差。

```sh
./build/mandel-ray-angles p/q
```

示例：

```text
$ ./build/mandel-ray-angles 9/56
9/56
11/56
15/56
$ ./build/mandel-ray-angles 25/56
25/56
31/56
$ ./build/mandel-ray-angles 1/3
1/3
2/3
```

计算依据：

- 约分后分母为奇数时，角度在倍增映射下是周期角，参数射线落在抛物参数（即双曲分量的
  根）上。除 `c = 1/4` 外，每个抛物参数恰有两条参数射线；`c = 1/4` 只有一条几何射线，
  对应角度 `0 = 1`。输入周期角时，程序用 partner-angle 算法计算另一条特征射线。
  例如 `1/3` 与 `2/3` 落在同一个抛物参数，`3/31` 与 `4/31` 也落在同一个抛物参数。
- 约分后分母为偶数时，角度是严格预周期角，参数射线落在 Misiurewicz 点。设该角度的
  预周期为 `l`、周期为 `n`，其 kneading 序列的预周期也是 `l`，最终周期为 `k | n`。
  若 `n/k > 1`，该 Misiurewicz 点共有 `n/k` 条射线，它们对应 `D^l(theta)` 的周期
  轨道中指标模 `k` 为 `0` 的那一组；若 `n/k = 1`，程序再检查周期轨道各角度的
  partner 是否形成包含输入角度的 primitive orbit portrait，从而区分单射线和双射线
  情形。确定 `D^l(theta)` 处的全部射线后，沿临界轨道逐层取原像，并在每一步选择
  包含已知轨道角度 `D^i(theta)` 的那一侧，直到回到临界值。
- 输出是原像集合，因此同一落点的所有角度都按同一组合规则得到，不要求预先知道落点的
  坐标；这也解释了为什么只知道一个角度就能恢复其余角度。

组合上限与 `mandel-ray-landpoint` 同量级：周期不超过 `1024`，且
`预周期 + 1 + 周期 <= 100000`。输入既可以是 `p/q`，也可以是不带分母的整数。
`0` 和 `1` 表示同一个角度；`c = 1/4` 只输出 `0/1`，不重复输出 `1/1`。

## 轨迹查看器

`mandel-ray-view` 是可选的 FLTK 图形程序：

```sh
./build/mandel-ray-view [--] <csv-file-or-directory> [...]
```

每个参数可以是 CSV 文件或目录。目录只扫描直接子级中的 `*.csv` 文件（不递归），并按
路径排序；以 `_landpoin.csv` 或 `_landpoint.csv` 结尾的文件被识别为落点文件，其余
CSV 当作轨迹。每个轨迹 CSV 会自动尝试加载同目录的 `<同名>_landpoin.csv`（也接受
`_landpoint.csv`）；直接传入落点文件时也会尝试加载同目录的对应轨迹 CSV。轨迹和落点
文件的表头都需含 `re`、`im` 两列，或备用 `x`、`y` 两列；列名大小写不敏感，支持
BOM、引号字段和 CRLF。缺少文件、无法解析的文件或不合法的行会在标准错误输出警告
并被跳过；如果没有任何有效数据，程序以非零状态退出。

```sh
./build/mandel-ray-view 1_3.csv
./build/mandel-ray-view output
./build/mandel-ray-view 1_2.csv output/1_3.csv
```

![轨迹查看器示例（左上角显示视图中心坐标）](doc/mandel-ray-view.png)

按 `C` 后的相对坐标视图（左上角先显示相对中心坐标，下方显示所选终点坐标）：

![按 C 后的相对坐标视图](doc/mandel-ray-view-origin.png)

放大后坐标轴刻度显示相对视图中心的偏移，左上角显示当前中心坐标：

![放大后的偏移刻度](doc/mandel-ray-view-offset.png)

启动时视图覆盖实轴和虚轴上的 `[-3, 3]` 范围，坐标轴等比例显示；窗口较宽时实轴方向会
多显示一些范围。操作：

| 操作 | 作用 |
| --- | --- |
| 鼠标左键拖动 | 平移视图 |
| 鼠标滚轮 | 以光标位置为中心缩放 |
| 方向键 | 平移视图 |
| `C` | 以离当前视图中心最近的轨迹终点为新原点 |
| `F5` | 在当前视图重新计算 M 集图像 |
| `F1` | 显示/隐藏全部快捷键说明 |
| `M` | 显示/隐藏 M 集图像 |
| `P` / `Shift+P` | 切换 M 集计算精度（`float` → `double` → `256` → `512` → `1024`，正/反向循环） |
| `[` / `]` | 在当前 M 集迭代上限基础上减少/增加 256（`Shift+[` / `Shift+]` 调整 2048） |
| `A` | 恢复 M 集迭代上限为随缩放自动计算 |
| `F`、`Home` 或左键双击 | 适配全部轨迹 |
| `1` | 根据可见角度区间选择二进制展开最短的有理角度并反推 |
| `2`–`9` | 仅搜索最终周期等于该数字的角度并反推 |
| `0` 或 `R` | 弹出对话框输入要搜索的最终周期（1 到 32） |
| `L` | 显示/隐藏图例 |
| `+` / `-` | 以视图中心缩放 |
| `Q` / `Esc` | 退出 |

窗口中以方块标出每条轨迹的起点、圆点标出终点，对应落点文件中的点以叉号 `x` 标出并
使用同一轨迹的颜色；右上角图例显示文件名、颜色和 `landing point` 标记，底部状态栏
显示当前光标位置的世界坐标。视图中心、缩放比例、拖动、滚轮缩放、刻度生成和可见矩形
都在 MPFR 中计算（视图精度约 1280 位），因此放大到 `1e-18` 甚至更远时鼠标拖动仍然
有效，坐标轴刻度显示的相对偏移也不会退化为 `0`。左上角面板和状态栏会根据缩放比例
自动增加显示的有效数字；坐标轴刻度显示相对视图中心的偏移量，正偏移带 `+` 号，绝对
坐标等于中心坐标加刻度偏移，因此放大后相邻刻度仍可区分。按 `C` 后，程序选择终点离
当前视图中心最近的那条轨迹，把它的终点作为原点：先按原始十进制文本用 MPFR 计算每个
点的 `坐标 - 新原点`，再把结果转为 `double` 用于显示；视图中心移到新原点，坐标轴和
状态栏坐标随之变为相对坐标，左上角中心面板标注 `relative`，其下方的面板显示所选终点
的完整精度坐标和轨迹文件名。轨迹点的显示坐标仍以 `double` 保存，因此读取 MPFR CSV
时会把其中的长小数舍入到 `double` 精度用于绘制；视图本身不受这一限制。适配全部轨迹
（`F`）和可见点计数也会包含落点；按 `C` 时落点同样按原始文本做相对坐标换算。

当前视图内可见的轨迹点少于 5 个时，程序会给可见的轨迹点加上小圆点标记（起点和终点
本来就以方块和圆点标出），并在绘图区底部提示 `No more detail available`。标记和提示
会在缩放、平移或按 `C` 后自动更新。

### M 集背景

查看器会在轨迹后方用逃逸时间算法绘制 Mandelbrot 集（默认显示，可用 `M` 隐藏）。迭代
从 `z = 0` 开始，`|z| > 2` 即视为逃逸；在迭代上限内没有逃逸的像素属于 M 集内部，固定
为黑色。逃逸像素按连续逃逸深度染成灰色：用当前可见图像中逃逸深度的最小值和最大值作为
黑、白两端，中间做对数压缩，使靠近集合边界的高逃逸深度区域仍能分辨出层次。若当前视图
没有逃逸像素则全黑；若所有逃逸像素深度相同则显示为白色。迭代上限随缩放比例自动增加
（256 到 8192）。如果自动上限不足导致 M 集边界出现光滑线段，可按 `]` 手动提高
上限（按 `[` 降低，`Shift` 配合 `[` / `]` 每次调整 2048），按 `A` 恢复自动计算。
手动调整量会保留在自动值之上，因此继续缩放后自动值仍会生效；调整会立即重新计算
M 集图像。

图像只在启动、按下 `F5`、按 `P` / `Shift+P` 切换精度、按 `C` 改变坐标原点或调整
迭代上限时重新计算。鼠标滚轮、拖动、方向键、`+` / `-`、`F` 适配以及窗口缩放都只对已缓存的 M 集
图像做缩放和平移，不会重新计算，因此放大到新区域后需要按 `F5` 才会得到该区域的清晰
M 集细节。状态栏右侧会显示本次计算使用的后端和精度，例如 `CPU double`、
`CPU MPFR 256`、`CUDA fixed 512`，以及迭代上限和耗时。CUDA 版本在运行时若找不到
可用显卡或调用失败，会自动回退到 CPU。

精度共有五档：`float`、`double` 和 256/512/1024 位任意精度。`P` 按
`float` → `double` → `256` → `512` → `1024` 的顺序循环，`Shift+P` 反向循环；也可以
用 `--precision float|double|256|512|1024` 指定启动精度（默认 `double`）。任意精度
档在 CPU 上使用 MPFR，在 CUDA 上使用定点整数运算：坐标和迭代值都是带
`16` 位整数位（含符号）的二进制补码定点数，因此 256/512/1024 档分别有
`240/496/1008` 位小数位。CUDA 不可用或调用失败时，任意精度档会回退到 CPU 的 MPFR
实现。

任意精度档使用当前视图的 MPFR 矩形计算 M 集采样坐标。按 `C` 后，程序还会保留所选
终点坐标的原始十进制文本作为原点，并把视图矩形与该文本在 MPFR 中相加，再交给 M 集
渲染器；因此即使放大到 `double` 已无法区分绝对坐标的深度，256/512/1024 档仍能按
对应位数采样 M 集边界。`float` 和 `double` 档仍使用对应的原生浮点类型，因此它们在
超出自身精度后无法分辨更细的结构；此时切换到任意精度档即可。

### 根据 M 集图像反推外射线角度

在查看器中放大到 M 集边界附近后，按 `1`、`2`–`9` 或 `0` 即可根据当前可见范围
手动指定周期进行反推：

1. 在当前视图的绝对参数矩形**边界**上均匀采样逃逸点（不扫描内部），用 Böttcher 坐标
   `phi_c(c)` 的辐角计算每个逃逸点的参数外角度
   `theta(c) = arg(phi_c(c)) / (2*pi)`，取这些角度的最小覆盖弧作为可见角度区间
   （跨过 `0`/`1` 时按圆弧处理）。角度计算会沿外部的对数导数积分把分支延续到无穷远，
   因此即使轨道在 Misiurewicz 点附近掠过排斥周期，也不会因主辐角跳变而把角度区间
   折叠成错误的小区间。
2. 按 `2`–`9` 时只搜索最终周期恰好等于该数字的角度；按 `0` 或 `R` 时在对话框中输入
   周期数（1 到 32）。候选有理角度 `p/q` 的约化分母不超过
   `denominator_factor / 角度区间宽度`。对每个候选角度，用与
   `mandel-ray-angles` 相同的组合算法求出与它落在同一个边界点的全部外角度，只保留
   全部落点射线都穿过当前可见角度区间、且至少包含两条射线的角度组。只允许极小的
   采样误差余量，不会把角度区间外的射线组当作可见组。
3. 按 `1` 时不再按周期枚举，而是直接在可见角度区间内选择规范二进制展开最短的
   有理角度：长度按预周期位数加最短循环节位数计算，有限二进制展开只计前缀位数，
   长度相同时取数值较小的角度。然后直接使用该角度所属的落点角度组（可以只有一条
   射线，也不要求组内所有射线都在可见区间内）。
4. 对每个角度组精确计算 `max(theta) - min(theta)`，按角度跨度从大到小依次计算落点；
   选择落点在当前视图内的第一个组。若在测试上限内没有落点落在视图内的组，则退回
   落地距离当前视图最近的组并提示落点在视图外。
5. 控制台输出所选角度组中每个角度的精确分数 `p/q`、角度跨度和落点坐标；视图中用
   亮黄色绘制这些角度的外射线轨迹，用红色叉号和圆点标出落点，并在左下角显示
   角度和落点信息。若所选落点原本在当前视图外，查看器会自动略微扩大视图，使落点
   和原先可见区域同时出现在画面中（控制台会提示 `view widened`）。

角度搜索范围由两个参数控制，可在启动时用命令行选项调整：

| 选项 | 含义 | 默认值 |
| --- | --- | --- |
| `--infer-period N` | 按 `1` 反推时允许搜索的最长周期（1 到 32） | `32` |
| `--infer-factor X` | 约化分母上限 = `X / 角度区间宽度` | `64` |
| `--infer-samples N` | 每条边的 Böttcher 角度采样点数（含角点，总采样数约为 `4N`） | `4096` |

实际搜索使用分母上限与周期上限的组合；放大后角度区间变窄，分母上限按反比增大。
由于分母上限最终被限制在 `2^31`，极深缩放时可能找不到分母更大的角度组；增加
`--infer-factor` 会扩大搜索范围，但也会增加搜索时间。只有当视图边框上存在逃逸点且
可见角度区间不超过半圈时才会进行反推；例如启动时的 `[-3, 3]` 全局视图会提示
角度区间过宽，需要先放大到边界附近。

## M 集动图与视频生成（mandel-ray-anim）

`mandel-ray-anim` 根据关键帧序列离线渲染 M 集动画，并可在每一帧上叠加外射线轨迹。它复用轨迹查看器绘制 M 集所用的
`mandelbrot_render.h` / `mandelbrot_render.cpp`（逃逸时间迭代、随缩放自动增加的迭代
上限、连续逃逸深度，以及可选的 CUDA 后端）：每一帧先写成 8 位灰度
PNG 图片，全部渲染完成后再调用 `ffmpeg` 把 PNG 序列合成为 GIF 动图或 MP4 视频。
合成 GIF/MP4 需要 `ffmpeg`（可用 `--ffmpeg` 指定路径或把它放在 `PATH` 中）；只生成
图片（`--format frames`）不需要 ffmpeg。

### 关键帧文件

关键帧文件每行一个关键帧，格式为

```text
time center_re center_im zoom
```

- `time`：时刻，单位为秒；必须非负且严格递增。
- `center_re`、`center_im`：视图中心的实部和虚部，十进制小数或科学计数法。
- `zoom`：缩放系数（大于 0）。`zoom = 1` 时图像较短的一边覆盖复平面 `[-3, 3]`
  （与查看器初始视图相同）；像素宽度为 `6 / (zoom * min(width, height))`，
  中心坐标与图像的宽高比无关。
- 空行以及 `#` 之后的内容会被忽略；也可以用逗号或分号代替空白分隔字段。
- 中心坐标和缩放系数按 MPFR 1280 位精度解析和插值（与查看器保存视图的精度相同），
  因此可以写几百位有效数字，不会先舍入到 `double`。

例如 `zoom.kf`：

```text
# time  center_re                        center_im                        zoom
0        -0.5                             0.0                              1
3        -0.7436438870371587047521915061  0.1318259042053119704931320564   1e4
6        -0.7436438870371587047521915061  0.1318259042053119704931320564   1e10
```

渲染：

```sh
./build/mandel-ray-anim --width 1280 --height 720 --fps 30 \
    --interpolation spline --format mp4 -o anim zoom.kf
```

默认输出目录是 `mandel-ray-anim-output`，帧目录为 `输出目录/关键帧文件名_frames`，
合成结果默认为 `输出目录/关键帧文件名.mp4`（或 `.gif`）。上例生成：

```text
anim/zoom_frames/frame_000001.png
...
anim/zoom.mp4
```

调试或快速检查时可以先用较小的尺寸、帧率和迭代上限，例如
`--width 160 --height 90 --fps 12 --precision 256 --max-iter 5000`。

### 叠加外射线轨迹

`mandel-ray-anim` 也可以在关键帧文件之后附加轨迹 CSV 文件或目录（可多次给出），
或使用可重复的 `--trajectory PATH` 指定：

```sh
./build/mandel-ray-anim --width 1280 --height 720 --fps 30 \
    --format mp4 -o anim zoom.kf 1_2.csv output
./build/mandel-ray-anim --format frames --trajectory output/1_3.csv \
    -o anim zoom.kf
```

轨迹输入与轨迹查看器完全相同：目录只扫描直接子级中的 `*.csv` 文件（按路径排序，
不递归），以 `_landpoin.csv` 或 `_landpoint.csv` 结尾的文件识别为落点文件；每个
轨迹 CSV 自动尝试加载同目录的 `<同名>_landpoin.csv`（也接受 `_landpoint.csv`），
直接传入落点文件时也会加载对应的轨迹 CSV。表头需含 `re`、`im` 两列，或备用
`x`、`y` 列。找不到、无法读取或解析失败的文件会在标准错误输出警告并跳过；如果
给了轨迹输入却没有任何有效数据，程序在渲染前报错退出。

轨迹按查看器的调色板画在每一帧的 M 集图像上：起点用方块、终点用实心圆标出；
当前视图内可见的轨迹点少于 5 个时，还会画出中间点的小圆。落点文件中的点用同色
叉号 `x` 标出，默认开启；`--no-landing-points` 关闭落点标记，`--landing-points`
重新开启。轨迹和落点坐标使用关键帧的 MPFR 视图变换投影，落点文件中的长小数优先
按原始十进制文本参与投影，因此深度放大时标记仍与画面位置对齐。轨迹只影响重新
渲染的帧；`--compose-only` 直接使用已有的 PNG 帧，不会重画轨迹。

### 时刻、帧数与插值

- 动画时长默认等于最后一个关键帧的时刻，也可以由 `--duration` 指定；`--frames N`
  则直接指定帧数。默认帧数为 `round(时长 * 帧率)`（至少 1 帧），第 `i` 帧
  （从 0 开始）在时刻 `i / 帧率` 渲染，因此最后一帧的时刻小于时长。需要精确的帧数
  或要在结尾多停留一段时间时，使用 `--frames` 或 `--duration`。
- 在第一个关键帧之前和最后一个关键帧之后保持首/末关键帧的值。例如希望动画在最后
  一个缩放位置停留，可以在更晚的时刻再写一个相同的关键帧。
- `--interpolation linear`（也接受 `polyline`）是折线插值；`--interpolation spline`
  是 C1 连续的三次 Hermite 样条，使用非均匀时刻网格上的 Catmull-Rom 切线。
  实部、虚部和对数缩放系数 `log(zoom)` 分别插值；缩放系数始终在 log 空间插值，
  所以折线缩放对应随时间指数增长的缩放，样条也不会产生非正的缩放系数。
  样条可能轻微过冲；需要严格的分段单调缩放时可使用折线。
- `--pan-timing screen`（默认）或 `time` 控制中心位置在关键帧之间的时间参数化。
  `screen` 在每段内按 `∫ dt/zoom` 重新参数化中心位置的进度，使缩放快速变化时中心
  在画面上的移动速度仍大致均匀；`time` 则直接按时刻线性或样条插值中心。两种模式在
  所有关键帧时刻的中心位置和缩放完全相同，缩放插值也不受该选项影响。`screen` 的
  进度参数由区间两端的对数缩放计算，因此与 `spline` 缩放的精确积分略有差别；对
  折线缩放则是精确的。
- 示例中的关键帧在 `--pan-timing time` 下会出现明显的画面跳变：在到达第 2 个关键帧
  （`zoom = 1e4`）之前，中心仍在按时间线性移动，而此时每帧的平移距离已经超过一个
  画面，并且中心穿过 M 集内部，于是会出现从全黑到大量细节的突变。默认的 `screen`
  模式把这段平移放到较低缩放时完成，在接近边界时只做平滑缩放，从而避免该跳变。

### 精度、迭代与输出

- `--precision auto|float|double|256|512|1024` 选择 M 集逃逸计算的精度，默认 `auto`：
  按动画中最深的缩放选择能分辨该缩放的较低档精度，从 `double` 开始，依次尝试
  `256`、`512`、`1024`。256/512/1024 档在 CPU 上用 MPFR，在 CUDA 上使用
  定点实现；`float`/`double` 超出自身精度后无法分辨更细的结构。若最深处连 1024 位
  也不够，程序会在标准错误输出警告；1024 位后端能分辨的缩放约为 `1e-300` 量级。
- 迭代上限默认使用与查看器相同的自动公式（由视图缩放得到，256 到 4096）。深缩放
  时这个上限可能不足以显示细节，此时用 `--max-iter N` 指定更大的上限，例如：

  ```sh
  ./build/mandel-ray-anim --width 800 --height 450 --fps 24 \
      --precision 256 --max-iter 100000 --format mp4 -o anim deep.kf
  ```

  如果一帧中有大量像素在迭代上限内没有逃逸，图像会偏黑；增加 `--max-iter` 通常
  能显示更多边界细节。使用自动上限时，如果某一帧完全没有逃逸像素，程序会在标准
  错误输出一次警告，提示检查 `--max-iter`。
- 亮度映射默认使用 `--tone equalize`：M 集内部为黑色，逃逸像素按连续逃逸深度在
  当前帧逃逸像素中的排名（分位数）映射到 `0..255`，即逐帧直方图均衡。这样即使在高倍
  缩放下，逃逸深度的分布只占很窄的区间，也能用满整个灰度范围；映射只取决于整体分布而
  不是单个最小/最大像素，因此亮度变化也不会被个别极端像素放大。`--tone viewer`
  恢复查看器的逐帧最小/最大对数压缩映射（旧行为）；默认的 `equalize` 是动画专用映射。
- 程序逐帧打印渲染用时、迭代上限和使用的后端（`CPU` 或 `CUDA`），`--quiet`
  可以关闭这些信息。

### 输出格式与选项

| 选项 | 含义 | 默认值 |
| --- | --- | --- |
| `-o, --output DIR` | 输出目录 | `mandel-ray-anim-output` |
| `--name NAME` | 帧目录和成品的基名 | 关键帧文件主名 |
| `--width N` / `--height N` | 帧的像素尺寸 | `640` / `360` |
| `--fps F` | 帧率 | `30` |
| `--duration T` | 动画时长（秒） | 最后一个关键帧的时刻 |
| `--frames N` | 直接指定帧数 | |
| `--interpolation M` | `linear`（`polyline`）或 `spline` | `linear` |
| `--pan-timing M` | 中心位置的时间参数化：`screen` 或 `time` | `screen` |
| `--precision P` | `auto`、`float`、`double`、`256`、`512` 或 `1024` | `auto` |
| `--max-iter N` | 迭代上限；`0` 表示自动 | `0` |
| `--trajectory PATH` | 轨迹 CSV 或目录，可重复；关键帧后的额外位置参数等价 | |
| `--landing-points` / `--no-landing-points` | 绘制 / 不绘制落点叉号 | 绘制 |
| `--tone M` | 亮度映射：`equalize`（直方图均衡）或 `viewer` | `equalize` |
| `--format F` | `mp4`、`gif`、`both` 或 `frames` | `mp4` |
| `--crf N` / `--preset NAME` | MP4（libx264）的 CRF 与预设 | `18` / `medium` |
| `--ffmpeg PATH` | ffmpeg 可执行文件 | `ffmpeg` |
| `--compose-only` | 不重新渲染，使用帧目录中已有的 PNG 合成 | |
| `--clean-frames` | 合成成功后删除帧目录 | |
| `--quiet` | 不打印逐帧进度 | |
| `-h, --help` | 显示完整帮助 | |

- 帧文件从 `frame_000001.png` 开始编号。再次渲染会先删除帧目录中旧的
  `frame_*.png`，避免残留帧被合成进成品。`--compose-only` 不删除已有帧，但要求
  `1..N` 号帧全部存在（`N` 由当前的关键帧、`--duration`、`--frames` 和 `--fps`
  决定，因此合成时应沿用渲染时的这些参数）。
- `--format gif` 使用 ffmpeg 的 `palettegen` / `paletteuse` 滤镜生成无限循环的 GIF；
  `--format mp4` 使用 libx264、`yuv420p` 和 `+faststart`。libx264 的 `yuv420p`
  要求宽高都是偶数，否则程序在渲染前报错；这时可以改用 `--format gif` 或调整尺寸。
- `--format both` 同时输出 GIF 和 MP4；`--format frames` 只生成 PNG 图片。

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
