# framework-adapter 0.4.0

[Release 附件](https://github.com/FlagRT/framework-adapter/releases/tag/framework-adapter-v0.4.0) · [训练和推理接口](v0.4/README.md) · [发布记录](RELEASE.md)

**离线镜像请固定安装 Release 的 wheel。** 昇腾、平头哥、昆仑芯共用这一份纯 Python 包。需预装 Python ≥3.10、PyTorch 和相应设备环境；不要与同名 0.3 版混装。在新环境中下载附件，核对 SHA-256 再安装：

```sh
set -e
printf '%s  %s\n' '11bf3699d9c15e6370d125483490f4258718b43f27b6c89fab9bb1eeb9a5f166' 'flagrt_framework_adapter-0.4.0-py3-none-any.whl' | sha256sum -c -
python -m pip install --no-index --no-deps ./flagrt_framework_adapter-0.4.0-py3-none-any.whl
python -c "from importlib.metadata import version; import flagrt_adapter as fa; assert version('flagrt-framework-adapter')=='0.4.0' and callable(fa.attach)"
```

**源码入口有版本区别。** 当前工作线的根目录与 `./v0.4` 都从 `v0.4/src` 构建 0.4.0。历史发布标签 [`99902b5`](https://github.com/FlagRT/framework-adapter/tree/99902b5112f87bec6a44ae4157bd8001bf4ddcfe/v0.4) 未改，标签的根目录仍为 0.3。需要从源码安装时，以下命令对这两种检出都适用（已预装构建工具）：

```sh
python -m pip install --no-index --no-deps --no-build-isolation ./v0.4
python -IB -m unittest discover -s v0.4/tests -v
```

未配置能力表时保留原生。昇腾 910C 上 Qwen3 的 FlagGems RMSNorm 整模异步训练尚未通过，保留原生。本包不依赖历史 vLLM 插件补丁。组件发布不代表新镜像或真机模型验收完成。

<details>
<summary>0.3 历史用法（复现时使用旧提交，不用于本次镜像）</summary>

以下内容仅对应 [0.3 源码快照](https://github.com/FlagRT/framework-adapter/tree/78358ab05da16878e91fa5775b3859ba0ba479d2)。旧 `src/`、CLI、`tools/build_local.py` 与 `probes/` 不属于 0.4.0，不要把旧目录加进当前环境的 PYTHONPATH。

FlagRT框架算子接入与安全回退的独立交付包。Python分发名`flagrt-framework-adapter`，导入名`flagrt_adapter`。本期源码候选0.3.0.dev4；历史dev3提交和标签保留。按固定提交构建，实测制品以SHA定位，尚未发布PyPI稳定版。

本仓是功能代码唯一维护位置；runtime-team只保留环境baseline/demo、模型集成测试、运行报告和历史实验探针。没有把device-context、FlagGems或模型代码复制进本仓。

## 范围

- PyTorch eager下SiLU/sigmoid/tanh/ReLU逐调用准入、临时注册与恢复、一阶反向；dev4增加限定embedding接入。
- ReLU使用`aten.relu`和`aten.threshold_backward(..., 0)`，支持`F.relu`/`torch.relu`/`Tensor.relu`的非原位入口。限定通过审核的形状/精度与有限输入；非有限输入保留原生（严格模式拒绝），反向非有限梯度停止，不盲目原生重试。硬件及模型资格由协调仓日期证据分别给出。
- 不满足输入/环境/审核记录条件时保持原生；目标执行异常停止，不盲目重试。
- 配置驱动的device-context双进程训练入口，仅接受已核对脚本哈希。
- 启动前识别可选依赖与已知失败组合；schema 2可要求目标，资格不足返回BLOCKED。预装包使用内容身份，不伪造Git提交。
- schema 3增加模型审核：精确环境、模型文件、实际训练配置及所选算子组合必须匹配，且单算子资格仍需通过。已知失败走原生，严格模式在训练前阻断；不自动判断在线精度。旧schema 1/2不含模型审核。
- 准入身份显式区分ascend/npu、kunlunxin/cuda和ppu/cuda，各自审核记录不能混用。兼容旧昇腾JSON；固定双rank训练CLI仍限昇腾，其他平台使用集成case。
- 兼容组合及训练v3补包验证以协调仓日期报告为准；完整三级回退、更多模型/框架按计划逐项推进。

## 本地构建验证

dev4新增schema4，将限定embedding两输入资格、`F.embedding`库调用及稠密一阶反向接入统一配置/启动审核。`FrameworkAdapter`在一个作用域内处理一元算子和embedding，训练回调及脚本入口共用它。旧schema1/2/3和独立`EmbeddingAdapter`保持兼容。PPU Qwen embedding三路通过，DeepFM统一embedding入口超差配置保留原生；逐组合成功/失败证据由协调仓维护。安装包默认不启用目标实现。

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

</details>
