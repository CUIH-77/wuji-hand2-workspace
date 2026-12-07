# 54 mm 方块：仿真、轨迹与空载检查

本部分只维护官方 54 mm 基准。SDK 接入、基础仿真、预设手势仍属于工作区保留功能。

## 官方仿真

```bash
./run-official-reorient.sh --trials 3 --viewer
# 不显示窗口，保存结果、完整轨迹和视频
./run-official-reorient.sh --trials 3
```

使用官方发布的 Hand 2 ONNX，复用 `eval_core.run_eval`、构景、PD、出力、观测及动作处理。
为避免安装完整训练框架，`cube_sim.load_runtime` 用等值轻量配置替代训练包装，
上游源码及数值保持不变。记录器只观察，不修改控制信号。

输出位于 `artifacts/cube-sim/<时间>-official/54mm/`：

| 文件 | 内容 |
|---|---|
| `result.json`、`official-eval.json` | 官方试验结果、版本、种子和记录说明 |
| `trajectory.npz` | 每个 0.01 秒物理步的关节/方块状态、目标角、原始动作及出力 |
| `control.npz` | 每个 0.02 秒策略步的观测、动作、目标角和目标方块姿态 |
| `preview.mp4`、`frame-*.png` | 首次试验的视频及截图 |

qpos/qvel 是步后状态；qacc/effort 对应该步的动力学求值，时间相位不同。
每条记录保留 trial 编号，仿真重置不能视为可直接执行的实体过渡。

替换为实际输出目录后回放：

```bash
./run-official-reorient.sh --replay artifacts/cube-sim/YOUR_RUN-official/54mm --speed .25 --loop
```

空格暂停，`R` 重播。循环仅用于仿真显示，回到起点时存在仿真状态跳转。

## 已完成验证

2026-12-07 三组种子 `20261207`、`20261208`、`20261209` 分别完成 3/3、5/5、5/5 次目标到位。
判据为姿态误差小于 0.2 rad 并保持 5 个控制步，单次最长 14 秒。
方块沿用官方密度，假设质量约 120 g；真实方块质量未测量。
这些是理想物体观测下的小样本结果，不是实机成功率。
机器可读摘要和截图保存在 `results/reorient-54mm/`；原始大文件留在本地 `artifacts/`。

记录器测试将最终 qpos、qvel、到位时间和试验结果与未插入记录器的官方运行逐项比较，完全一致。

## 本地保护检查

```bash
./run-cube-sim.sh --trials 1
```

这个入口改变了控制器，使用低出力和限速目标，同时监测实际状态；不能把其结果当作官方原参数结果。
任何保护停止都会锁定并中止当前批次，不自动清错、重试或重新使能。

`MotionLimits` 是本地调试阈值，不是厂家认证安全边界：目标速度 0.20 rad/s、
目标加速度 0.50 rad/s²；实际速度超过 0.50 rad/s、实际加速度超过 5 rad/s²触发停止。
另有位置、出力、跟随误差、状态时效检查。真实集成默认还要求诊断、温度及 Enabled 状态。
保护类只能检测和抛错，本身不发送实体失能包。

## 完整幅度轨迹准备

先获取新的只读快照，再替换实际仿真目录：

```bash
.venv/bin/python -m hand_control.readiness --sn YOUR_SERIAL_NUMBER --output artifacts/hand-snapshot.json
wuji-sim/.pixi/envs/mujoco/bin/python prepare_faithful_replay.py \
  artifacts/cube-sim/YOUR_RUN-official/54mm --snapshot artifacts/hand-snapshot.json
```

从成功试验中选择处于原有软限位内的关节反馈轨迹，保留每个源位置采样点。
使用无过冲分段三次插值、零端点速度及时间拉伸限制指令导数，不裁角或缩小动作幅度。
位置越界不能通过降速修复；没有符合限位的成功试验时直接拒绝。

`--gravity-compensation` 是离线控制器实验，重力前馈和 PD 合计仍受原出力限制；
`--time-stretch 2` 同时进一步放慢接近动作和轨迹，不改变监测阈值。
源码会检查源姿态的自接触，并对空载模型每个物理步的实际响应进行保护检查。

## 当前未通过的部分

- 原保护版会在策略运动前的 0.01 秒停机。以实体只读姿态初始化时，拇指根关节首步约
  `-46.29 rad/s²`，初始无接触。诊断对照表明该首步响应来自模型重力。
- 有一条完整约 52° 幅度、原长 1.22 秒的成功轨迹，约 110.31 秒参考已满足指令限制。
- 加重力补偿并进一步拉伸到约 220.61 秒后，空载动态检查仍在 112.51 秒因无名指 S3
  （索引 14、NID 18）加速度 `17.61 rad/s²` 停止；该处模型有无名指尖与小指侧面接触。
- 这不能证明之前实体空载 NID 18 Stall 一定由同一原因引起，实物原因仍需检查。

产物固定保留 `real_hardware_permitted=false`。本工作区尚未实现或开放完整轨迹的实体执行入口；
没有完成实物方块转动闭环。参考指令合规不代表实体响应已验证。
