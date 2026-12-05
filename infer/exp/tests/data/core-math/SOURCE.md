# CORE-MATH 的 binary64 exp 难例表

- 文件：`exp.wc.xz` 是 `exp.wc` 的 xz 压缩（6,276,396 字节，sha256 `1db73cb19474f78ea205edccf0449625d426b52d8eb1b8991e5c7b1033a564c6`）。解压后就是原文件：25,400,537 字节，sha256 `8c62a01572eb5c66d0303f287ca528fffbb69f3d3935ca29f852f656553b128b`，1,129,433 个输入（其中 1,129,363 个不同）。
- 来源：https://gitlab.inria.fr/core-math/core-math/-/raw/master/src/binary64/exp/exp.wc
  （2026-11-03 下载；最后改动这个文件的提交是 `84fef47b7c7759ef389d370cb1f20d645062f7b4`，2026-10-19，Paul Zimmermann）。
- 许可：MIT（文件开头自带许可声明；仓库的 `LICENSE` 一并存在这里）。CORE-MATH 项目：https://core-math.gitlabpages.inria.fr/
- 内容：113 万个输入，大部分是用 BaCSeL（基于格约化的难例搜索）找到的 exp 难舍入输入（文件注释：大多数输入 x 的 e^x 在舍入位之后至少有 41 个相同的位），另有上溢、下溢、次正规结果、特殊值等。
- 用法：只当测试数据（`tests/hard_cases.py`）。没有看、也没有用 CORE-MATH 的任何代码。
