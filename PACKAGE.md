# framework-adapter 本地交付包

## 用途与现状

版本0.2.0新增配置加载、训练作用域与可安装训练入口。仅支持已核对哈希的device-context昇腾双进程训练脚本，不是通用训练框架。迁移前精确wheel已完成独立NPU三路安装验收；报告位于runtime-team的dev/framework-adapter/docs/训练入口配置接入验证-20261020.md。新构建产物与旧产物以各自哈希区分。

这是Python源码/wheel交付，不是新镜像。提供PyTorch eager下SiLU、sigmoid的实验接入与执行前原生保留；不包含内核，不证明完整三级回退。
本地CPU验证使用已有Python≥3.10、torch、setuptools、wheel及pip，不联网安装依赖，不替换厂商torch。
镜像基线及标准容器demo保留在runtime-team的dev/framework-adapter/cases/；当前成功组合用ascend-official-unary，训练v3的shmem阻塞单列，不用CPU结果替代硬件验收。
容器基线按公共baseline.py生成；本地包的`local.baseline.json`只是构建/测试清单，不冒充flagrt.baseline/v1。

## 复现

从源码方向目录运行一条命令（输出目录必须不存在）：

```bash
python tools/build_local.py --output /绝对路径/新的交付目录
```

会快照源码、离线构建wheel、独立目录安装、从安装目录运行测试和CPU demo。无卡、无模型、无FlagGems依赖。
结果目录包含source/、wheels/、tests/、demo/、installed/、日志及local.baseline.json。
文件可移动；baseline中的命令记录为当次绝对路径，不用于移动后盲目重放。
交付目录的source/包含独立重建材料，可在source/内再次执行上述build_local.py命令，输出到另一个新目录。
收到包后可用自己的已准备环境执行`python -m pip install --no-deps --no-index wheels/<实际文件名>.whl`，然后`python demo/native_cpu.py`。

## 验证

构建入口退出0并输出overall: PASS表示安装包的CPU控制与原生demo通过；非0为无法完成验证。完整日志留输出目录。
测试检查导入来自installed，不使用源码bootstrap；目标执行的控制测试仍使用模拟注册，不能证明FlagGems内核正确。
默认没有资格记录，原生执行。`OperatorPolicy`逐算子持有精确环境与输入范围；`ElementwiseAdapter`接收policies、environment、runtime和gems。
资格实验与审核边界见完整源码docs/资格验证与审核流程.md；不提供自动批准或跳过正常准入的参数。当前交付没有新增NPU资格记录。
runtime需提供synchronize，gems需提供use_gems(include=...)；真实使用必须由启动器核实这些来源和环境身份。
训练前向/反向须在同一个上下文内，一阶梯度、独占eager进程；异常上抛停止，不重试已经执行的目标。不支持任意并发注册、融合、compile/export或跨芯片热迁移。
sigmoid反向使用保存的输出；SiLU反向使用保存的输入。未启用的算子及不支持的输入保持原生。事件含operator/backend/stage/reason，聚合计数和逐算子计数分开。

硬件回归入口、镜像ID、模型及设备需求见完整runtime-team仓的dev/framework-adapter/cases/ascend-train-v3/README.md（本CPU交付包不复制容器基座或模型）；没有协调空卡和批准资格时不得将本地PASS写成NPU PASS。

## 安装后的训练入口

在已核准的NPU环境安装wheel（使用--no-deps，不覆盖厂商torch）后，准备DC_ROOT、DC_BACKEND=ascend、DC_DIST_BT=hccl、DC_MODEL、DC_OUT_DIR及MAX_STEPS/BATCH/SEQ/LR；环境身份仍须由容器启动器核实，FLAGRT_VERIFIED_IMAGE_ID不能随意填写。

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 \
  --module flagrt_adapter.train_cli --config /绝对路径/on.json
```

`python -m flagrt_adapter.train_cli --help`或`flagrt-adapter-train --help`可在无卡环境检查入口。不能直接用单进程命令代替torchrun训练。

包外配置保留在demo/training-configs，off/on/unqualified三例不默认签发资格。on.json中的/records路径是容器示例，使用方须指向已审核记录及其原始证据。包不包含模型、runtime、FlagGems、编译器或凭证。

已有训练代码也可显式调用`flagrt_adapter.config.load_config`和`flagrt_adapter.training.execute_training`；后者只报告作用域执行结果，上游任务判据需调用方另外核对。此接口依然受eager独占作用域、一阶梯度等限制。
