# 在其他主机部署

本仓库包含 SDK 接入、基础仿真、预设手势控制和 **54 mm 方块**工作。
部署脚本只恢复源码和模型资源，不连接或使能实体手。

## 已验证环境

| 项目 | 版本或状态 |
|---|---|
| 系统 | Ubuntu 22.04 x86_64 |
| GPU | RTX 3080，10 GiB；本机驱动 595.112.07 |
| SDK Python | 3.12.7；`wuji-sdk==2026.12.7` |
| 仿真 Python | Pixi 锁定环境中的 3.11.18 |
| MuJoCo / NumPy | 3.11.0 / 2.4.6 |
| ONNX Runtime | 1.23.2，CPUExecutionProvider |
| 可选 GPU 物理 | mujoco-warp 3.11.0、warp-lang 1.17.0 |
| 模型 | wuji-hand2-2-description 2026.11.18 |
| 实体适配 | 右手、硬件 0.2.0；已核实固件 3.2.0 |

显卡驱动需要适配目标主机的 GPU。本机版本是验证记录；GPU Warp 需要可用的 CUDA 驱动。
官方方块策略评估使用 CPU 物理和 CPU ONNX 推理，图形显示及离屏渲染需要可用的 OpenGL/EGL。
当前流程不依赖 Isaac Sim、Isaac Lab、训练环境或相机。
未来实物方块闭环需要另行部署视觉观测，当前空载轨迹准备不等同于该闭环。

## 1. 基础工具及固定源码

准备 Git、Python 3.10 及以上、[uv](https://docs.astral.sh/uv/)、
[Pixi](https://pixi.sh/)（本机 0.86.0，仓库要求至少 0.84.1），以及可用的系统图形库。
从本仓库根目录执行：

```bash
python3 scripts/setup_workspace.py
python3 scripts/setup_workspace.py --check
```

脚本按 `upstream.lock.json` 恢复三套官方仓库，并初始化 mjlab 子模块。
现有目录版本不同或有已跟踪修改时停止，不自动覆盖。

## 2. 仿真环境和官方模型

```bash
cd wuji-sim
pixi install --locked -e mujoco
# 可选：运行基础 Warp GPU 例程时再安装
pixi install --locked -e mujoco-warp
cd ..
python3 scripts/fetch_reorient_assets.py
```

资源包约 236 MiB，下载后校验 SHA-256，保存在当前用户的
`~/.cache/wuji-sim/wuji-mjlab-v2026.10.22-assets.zip`。
离线主机可以手动复制同一资源包至该路径，再运行：

```bash
python3 scripts/fetch_reorient_assets.py --check
```

策略和资源包不提交 GitHub。`cube_sim.py` 首次运行从已校验压缩包提取 Hand 2 ONNX。

## 3. SDK 和网页控制环境

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv venv --python wuji-sim/.pixi/envs/mujoco/bin/python .venv-control
uv pip install --python .venv-control/bin/python -r requirements-control.txt
```

需要 WUJI CLI 时按[官方快速开始](https://docs.wuji.tech/docs/zh/wuji-hand/latest/quick-start)
单独安装；当前源码入口不依赖 CLI。不要直接复制旧主机的虚拟环境和 `.pixi/`。

## 4. 验证及启动

```bash
wuji-sim/.pixi/envs/mujoco/bin/python -m unittest test_official_reorient test_motion_safety -q
.venv-control/bin/python -m unittest hand_control.test_core hand_control.test_http hand_control.test_readiness -q
./run-sim.sh
./run-hand-control.sh
./run-official-reorient.sh --trials 3 --viewer
```

网页默认绑定 `127.0.0.1:8765`，默认仅预览。以 `--allow-real --sn YOUR_SERIAL_NUMBER`
启动才允许在网页上主动配置限位和使能。这会允许真实运动，需按 README 的现场流程操作。

## 5. 实体主机配置

- 配置设备网段：原主机网卡为 `enp5s0`、地址 `192.168.1.50/24`，设备为
  `192.168.1.111:50001`。新主机使用自己的网卡名和无冲突地址，迁移时重新核对设备配置。
- 用 `--sn` 指定目标设备。脚本现有默认值属于原验证设备，不代表新设备自动适配。
- 仿真轨迹按掌心朝上建模。实体固定腕部或底座、保留手指活动空间后，再采集新的只读状态。
- 不复制旧的状态快照当作当前状态；不自动升级新设备固件，不自动使能。
- 之前空载 NID 18 Stall 尚未排除；完整轨迹的实机回放检查也尚未通过。

只读检查命令：

```bash
.venv/bin/python -m hand_control.readiness --sn YOUR_SERIAL_NUMBER --output artifacts/hand-snapshot.json
```

SDK 断开连接不等于电机失能；现有停止逻辑依赖主机和设备通信。
