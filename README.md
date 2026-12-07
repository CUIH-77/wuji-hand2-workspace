# WUJI Hand 2 工作区

用于 WUJI Hand 2 的 SDK 接入、基础仿真、预设手势控制，以及官方 **54 mm 方块转动**策略复现。
使用官方已训练的 ONNX，没有在本机重新训练。完整仿真轨迹已记录，实体轨迹回放尚未通过检查。

![54 mm 方块官方仿真](results/reorient-54mm/preview.png)

## 已完成的工作

| 部分 | 当前状态 |
|---|---|
| SDK 与实体通信 | 已安装 SDK，验证读取 20 关节、温度、诊断及失能；验证设备固件 3.2.0 |
| CPU / GPU 仿真 | MuJoCo CPU、MuJoCo Warp 已安装；RTX 3080 驱动、CUDA 物理及 EGL 渲染已验证 |
| 基础例程 | 模型查看、MIT 跟踪、无窗口运行、视频和轨迹导出已验证 |
| 预设手势网页 | 张开、半握、握拳、捏合；只读连接、限位配置、主动开启实体跟随及停止已实现 |
| 官方 54 mm 转方块 | 三组种子完成 3/3、5/5、5/5 次仿真目标到位，完整状态和策略记录已保存 |
| 轨迹准备 | 已实现完整幅度保留、时间拉伸、限位及空载动力学检查；实体执行未开放 |

小样本仿真使用理想物体位姿，不代表实物成功率。摘要见 [results/reorient-54mm](results/reorient-54mm/summary.json)。

## 部署与依赖

详细步骤见 [其他主机部署](docs/deployment.md)。三个官方仓库的精确提交记录在
[upstream.lock.json](upstream.lock.json)，不将其完整源码和虚拟环境重复提交。

```bash
# 安装 Git、uv、Pixi 后，从本仓库根目录执行
python3 scripts/setup_workspace.py
cd wuji-sim
pixi install --locked -e mujoco
cd ..
python3 scripts/fetch_reorient_assets.py
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv venv --python wuji-sim/.pixi/envs/mujoco/bin/python .venv-control
uv pip install --python .venv-control/bin/python -r requirements-control.txt
```

当前验证环境为 Ubuntu 22.04、Python 3.11/3.12、MuJoCo 3.11.0、SDK 2026.12.7。
当前流程不需要 Isaac Lab 或完整训练环境。官方来源及资源说明见 [NOTICE.md](NOTICE.md)。

## 基础仿真

```bash
./run-sim.sh
./run-sim.sh examples/mujoco/03_mit_tracking.py --hand right
./run-sim.sh examples/mujoco/03_mit_tracking.py --hand right --headless --write-trajectory
```

可选 GPU 物理环境：

```bash
cd wuji-sim
pixi install --locked -e mujoco-warp
cd ..
WUJI_SIM_BACKEND=mujoco-warp ./run-sim.sh
```

`run-sim.sh` 支持 `WUJI_SIM_SOFTWARE_RENDERING=1` 强制软件渲染。
基础仿真输出位于 `wuji-sim/artifacts/`。

## 预设手势与实体状态

```bash
# 默认仅预览；地址为 http://127.0.0.1:8765
./run-hand-control.sh --sn YOUR_SERIAL_NUMBER

# 只读状态快照，不使能、不发送运动指令
.venv/bin/python -m hand_control.readiness --sn YOUR_SERIAL_NUMBER --output artifacts/hand-snapshot.json
```

需要真实运动时，以 `./run-hand-control.sh --allow-real --sn YOUR_SERIAL_NUMBER` 启动。
该工具只适配已核对的右手、硬件 0.2.0；连接前固定设备、保持空载并清空手指活动范围。

网页先“连接实体手”读取状态，核对后主动“应用模型软限位”，再主动“开启实体跟随”。
使能时从当前实测姿态开始。四种手势共享限速目标，切换时先经过张开姿态；
目标角速度最多 0.20 rad/s，出力上限不高于原设置及本地 0.08～0.25 N·m 上限。
点击停止或按 Esc 会尝试失能；失败时尝试 SDK 软件急停并报告错误。

网页心跳、反馈超时、循环延迟、跟随误差、越界或非零故障码都会触发停止。
停止后尝试恢复原控制模式、力矩上限和滤波；主动配置的软限位保留。
SDK 断开连接不等于失能，软件停止依赖主机与设备通信。

现场曾出现空载无名指 S3／NID 18 `0x0007 Stall`，约 1 秒后自动清除；实物原因尚未排除。
程序会停止并记录，不通过忽略提示或提高出力继续运行。
当前诊断和最近历史事件分开展示；事件位于本地 `artifacts/hand-control/`。

## 54 mm 方块工作

```bash
# 保持官方原参数，现场计算策略并显示；结束后窗口关闭
./run-official-reorient.sh --trials 3 --viewer

# 无窗口评估，保存完整记录、视频和截图
./run-official-reorient.sh --trials 3

# 本地低出力保护版，与官方原参数评估分开
./run-cube-sim.sh --trials 1
```

完整记录、仿真回放、空载参考准备和当前未通过项见 [54 mm 方块说明](docs/reorient-54mm.md)。
上述方块入口仅维护 54 mm。记录器不改变官方物理运行，保护版会改变控制器，二者不能混为同一结果。

完整幅度回放检查仍有指间接触和实际加速度超限，所有产物保持 `real_hardware_permitted=false`。
目前没有开放完整轨迹实体执行，也未部署实物方块视觉闭环。实体需按掌心朝上固定腕部或底座，
让手指全程不触桌面；安装完成不等于轨迹检查已通过。

## 测试

```bash
wuji-sim/.pixi/envs/mujoco/bin/python -m unittest test_official_reorient test_motion_safety -q
.venv-control/bin/python -m unittest hand_control.test_core hand_control.test_http hand_control.test_readiness -q
```

测试包含记录器与官方物理结果一致性、完整幅度插值、指令导数限制、锁定停止、网页接口和只读 SDK 契约。
实体运动未纳入自动化测试。

## 提交 GitHub

[github-files.txt](github-files.txt) 是发布文件白名单，整理方式见 [GitHub 文件清单](docs/github-files.md)。

```bash
python3 scripts/export_github.py
```

将生成的 `dist/github/` 作为待提交目录。导出不会上传、提交或删除本地历史；
虚拟环境、官方仓库副本、模型压缩包、原始轨迹视频、实体快照与日志均不包含在内。
