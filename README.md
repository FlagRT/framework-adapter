# framework-adapter

FlagRT框架算子接入与安全回退的独立交付包。Python分发名`flagrt-framework-adapter`，导入名`flagrt_adapter`。当前源码候选0.3.0.dev2，历史dev0提交和v0.2.0标签保留。候选按精确提交构建安装，不是正式稳定版或PyPI发布。

本仓是功能代码唯一维护位置；runtime-team只保留环境baseline/demo、模型集成测试、运行报告和历史实验探针。没有把device-context、FlagGems或模型代码复制进本仓。

## 范围

- PyTorch eager下SiLU/sigmoid/tanh逐调用准入、临时注册与恢复、一阶反向。
- 不满足输入/环境/审核记录条件时保持原生；目标执行异常停止，不盲目重试。
- 配置驱动的device-context双进程训练入口，仅接受已核对脚本哈希。
- 启动前识别可选依赖与已知失败组合；schema 2可要求目标，资格不足返回BLOCKED。预装包使用内容身份，不伪造Git提交。
- schema 3增加模型审核：精确环境、模型文件、实际训练配置及所选算子组合必须匹配，且单算子资格仍需通过。已知失败走原生，严格模式在训练前阻断；不自动判断在线精度。旧schema 1/2不含模型审核。
- 准入身份显式区分厂商与框架设备接口：ascend/npu和kunlunxin/cuda不能互用资格。兼容旧昇腾JSON；P800实测状态以协调仓报告为准，训练CLI未扩至P800。
- 不宣称完整三级回退、训练v3兼容、多芯片或任意模型支持。

## 本地构建验证

使用已有Python≥3.10及torch/setuptools/wheel/pip：

```bash
python tools/build_local.py --output /absolute/path/to/new-output
```

离线构建wheel、隔离安装并执行CPU控制及示例/入口检查；具体测试数以该次构建结果为准；不安装或覆盖厂商torch。输出保留源码/依赖/命令/哈希，可从source目录独立重建。安装使用`pip install --no-deps --no-index <wheel>`。

训练调用、环境前提和限制见[PACKAGE.md](PACKAGE.md)，资格审核见[说明](docs/资格验证与审核流程.md)，三路线设计见[方案与接口入口](docs/README.md)。配置例子在demo/training-configs；测试在probes，包实现仅在src。

## 验证来源

当前候选变更、精确实测包和发布顺序见[发布准备](RELEASE.md)。训练CLI新增单机双rank更新前门控；10-28旧官方910C环境正常各3步、前向/反向故障均双方0次更新调用。不是跨机恢复、优化器更新后的原子回滚或完整三级回退。

迁移前0.2.0精确wheel已在910C旧官方镜像上完成无源码挂载的关闭/开启/无资格三组双进程训练，各3步；不是训练v3验收。迁移时包源文件不改算法，重新构建、安装和两仓测试单独验证，不把新wheel哈希冒充旧实测产物。

集成报告由[协调仓](https://github.com/FlagRT/runtime-team/tree/cgu135/framework-adapter/dev/framework-adapter)维护。兼容范围以对应日期报告及固定版本记录为准，不追随未审核的latest。
