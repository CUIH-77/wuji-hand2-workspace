# GitHub 文件整理

`github-files.txt` 是提交文件白名单，范围覆盖当前工作区；其中转方块仅保留 54 mm 主线。
导出命令不会删除本地历史、上传 GitHub 或提交 Git：

```bash
python3 scripts/export_github.py
```

结果在 `dist/github/`，可以作为新 GitHub 仓库的根目录。非空输出目录会被拒绝；
再次导出可使用 `--output dist/github-next`。需要同时维护根目录和白名单中的文件。

| 提交部分 | 文件 |
|---|---|
| 项目说明 | `README.md`、`NOTICE.md`、`docs/` |
| 固定依赖及部署 | `upstream.lock.json`、`requirements*.txt`、`scripts/setup_workspace.py`、`scripts/fetch_reorient_assets.py` |
| 基础仿真 | `run-sim.sh` |
| 手势与实体状态工具 | `hand_control/`、`run-hand-control.sh` |
| 54 mm 官方仿真 | `cube_sim.py`、`official_reorient.py`、`run-official-reorient.sh` |
| 54 mm 本地保护与轨迹准备 | `motion_safety.py`、`cube_sim_guarded.py`、`prepare_faithful_replay.py`、`run-cube-sim.sh` |
| 测试 | 根目录的两份保留测试、`hand_control/test_*.py` |
| 小体积结果 | `results/reorient-54mm/summary.json`、`preview.png` |
| 导出机制 | `.gitignore`、`github-files.txt`、`scripts/export_github.py` |

不提交：虚拟环境、`.pixi/`、三个上游完整目录、236 MiB 资源压缩包、ONNX、
原始 NPZ/视频、`artifacts/`、实体快照、故障日志、缓存和机器专属配置。
上游通过固定提交恢复，模型通过官方发布地址和 SHA-256 恢复。

原小幅预览实验 `prepare_air_replay.py`、对应启动器和测试留在本地，不进入发布白名单。
整理前完整 README 保存在本地 `.local-history/README-before-github.md`。
已有本地历史运行数据未删除。旧文档中的其他尺寸实验不进入本次发布文档和结果摘要。

导出后可以在导出目录执行 `git init`，核对 `git status`，再添加自己的 GitHub remote。
当前未选择远端仓库，也未进行远端发布。
