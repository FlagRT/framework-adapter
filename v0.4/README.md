# flagrt-framework-adapter 0.4.0 · 框架接入与安全回退

在预装 PyTorch 的 Python 3.10+ 独立环境中，下载 [Release](https://github.com/FlagRT/framework-adapter/releases/tag/framework-adapter-v0.4.0) 的 wheel，进入下载目录运行：

```sh
python -m pip install --no-index --no-deps ./flagrt_framework_adapter-0.4.0-py3-none-any.whl
python -c "from importlib.metadata import version; import flagrt_adapter; print(version('flagrt-framework-adapter'))"
```

组件沿用宿主的 PyTorch、设备插件和算子库。0.3 与 0.4 共用分发名和导入名，接口不同，勿混装。默认无硬件放行项；训练或推理不传能力表时保留原生并统计原因。昇腾 910C 上 Qwen3 的 FlagGems RMSNorm 异步整模训练尚未通过，请保留原生。

```python
import flagrt_adapter as fa

# 调用方已 runtime.use(...)、放置模型和数据，config 由镜像入口给出
with fa.attach(model, runtime=runtime, phase="train", mode="runtime",
               enabled=True, config=config) as run:
    train(model)  # 含 checkpoint 重算、反向与更新
print(run.report())
```

## 可以替换，不等于推荐开启

先用调用方提供的能力表判断能否执行。没有规则、实测未通过（`verified=False`）、版本不匹配、训练缺反向等都保留原生。通过后才看 `prefer_native`：为真时默认使用原生，只有点名的算子才会试用目标实现。总开关关闭、运行时输入限制和黑名单始终优先。组件不自行变化审核结果，也不根据本次耗时修改下次策略。

```python
from dataclasses import replace
trial = replace(config, opt_in=("rms_norm",))  # config 应来自已核对的环境和能力表
with fa.attach(model, runtime=runtime, phase="train", config=trial) as run:
    train(model)
print(run.report()["summary"])
```

也可以设 `FLAGRT_ADAPTER_OPT_IN=rms_norm,silu`，覆盖 config 的点名列表；空字符串清空，未知名称或通配符拒绝。它不生成规则、不扩大范围，也不关闭其他已推荐项。每次 attach 只读取一次环境变量。没有匹配项时无需加载提供方代码。

| 模块 | 适配范围 | 不放行的边界 |
|---|---|---|
| SiLU、Sigmoid | CPU 对照；外部提供方须有同环境规则 | 原地调用、缺少可训练反向等走原生 |
| Transformers Qwen3RMSNorm | 需 `qwen3_rms_norm=True` 和 `rms_norm` 规则；冻结 FP32 权重、单尾维、eps=1e-6。FlagGems 训练路径以局部反向节点将上游梯度转连续 | 不把普通 RMSNorm 或权重可训练的模型当成同一能力。仅样例提供已测环境的显式试用配置 |
| Linear、Embedding | `cpu_control(include_weights=True)` 额外启用 CPU ATen 对照，保留参数和 padding | 不将 mm/addmm 当作完整 Linear；尚不放行这两类的 FlagGems 入口。稀疏梯度、max_norm、按频率缩放保留原生 |

## 使用和统计

- 推理使用同一接口，改为 `phase="inference"`；调用方负责 `model.eval()` 和 `torch.inference_mode()`。不替调用方选择设备、切换混合精度或改动训练状态。每个进程先挂载、再包标准 DDP，在全部反向完成后退出。不同线程可执行前向；进入、退出和读取报告须在无并发调用时进行。不要在作用域内切换后端、修改模块或重新绑定。
- `FLAGRT_ADAPTER_ENABLED=0|1`、`FLAGRT_ADAPTER_MODE=runtime|audit` 在进入时覆盖参数。1 只允许使用已匹配的规则。关闭也挂载并计数；完全不挂载才是裸原生。没有规则默认原生；CPU 演示显式使用 `runtime=None, config=fa.cpu_control()`，只改变调用入口，仍是 ATen。
- 匹配精确的 `nn.SiLU`、`nn.Sigmoid` 和按需启用的 Transformers `SiLUActivation`。不拦截函数、子类、原地实现、融合、编译图或 vLLM；原地保留原生。已有实例 forward 拒绝覆盖。FSDP/FSDP2、DataParallel 和先包 DDP 不支持，不改参数、分片或梯度钩子。退出恢复本次绑定，冲突报错，不覆盖别人新写的 forward。
- 宿主通过 `runtime.current()` 提供后端 name 和 device_type，通过 Config 提供**实际**芯片和镜像标识；审核方另给 Capability（Stack + 数据范围）。组件匹配 torch、库版本及以上标识；不自行鉴别宿主镜像或推断芯片型号。仅匹配后解析库函数。训练要求 backward 资格；动态输入只查元数据，混合精度和连续化复制按能力显式允许。prefer_native 只用于同环境有性能依据的择优回退。无资格与性能较差不是一回事。
- `report()` 为进程内 JSON 汇总。modules 是挂载实例数，policy 是入口决策（recommended、opt_in 或原生原因），ops 是实际分算子计数。summary 的 calls = target + native + errors，native_reasons 按原因分组。含完成的重算调用，不等同于反向次数、异步执行完成或数值通过。执行错误向外抛，不重试；调用方负责异步错误检查及多进程联停。可交给诊断工具读取，未接入 FlagPerf 上传端。
- 离线 `mode="audit"` 另传 `flagrt_adapter.audit.Workload`：预期和实测指纹由外层分别提供，按模块路径核输入形状和 dtype、检查有限值及退出时 dispatcher。旧版严格逐次及梯度审核继续在原冻结环境单独复核；本版不迁移历史资格，不把 audit 计入性能。
- 本地：`PYTHONPATH=src python -B -m unittest discover -s tests`。DDP 测试需要 Gloo 本机回环，单进程可追加 `-p test_binding.py`。示例和实际结果由集成目录维护。
