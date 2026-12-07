# 上游项目与资源

本工作区复用 Wuji Technology 的官方 SDK、仿真库、手模型及转方块策略。
上游源码不随本仓库重复打包，由 `upstream.lock.json` 和部署脚本固定版本恢复。

- https://github.com/wuji-technology/wuji-sdk
- https://github.com/wuji-technology/wuji-sim
- https://github.com/wuji-technology/wuji-mjlab
- https://github.com/wuji-technology/wuji-description

上游项目及发布资产的许可证以对应版本中的 LICENSE、NOTICE 和资源说明为准。
`cube_sim.py` 会在运行时加载官方构景和评估代码；未改动上游文件。
`results/reorient-54mm/preview.png` 是使用官方模型与场景生成的仿真截图。
本工作区没有重新训练或宣称拥有官方发布策略。
