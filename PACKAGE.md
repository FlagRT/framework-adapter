# framework-adapter 本地交付包

> **0.4.0** 使用 [Release 附件](https://github.com/FlagRT/framework-adapter/releases/tag/framework-adapter-v0.4.0)。仓根构建和历史标签的区别见[安装说明](README.md)。以下工具和命令仅用于复现 [0.3.0.dev4](https://github.com/FlagRT/framework-adapter/tree/78358ab05da16878e91fa5775b3859ba0ba479d2)，勿在当前工作线上使用旧打包脚本。

## 用途与现状

本期源码候选0.3.0.dev4新增版本化训练回调入口、PPU身份、ReLU及schema4 embedding配置。启动器提供实际模型/配置身份、同步训练函数及结果判据，适配包统一负责准入、作用域和报告；旧CLI继续可用。接入契约及待确认项见[公共训练回调接口](docs/公共训练回调接口.md)，无卡运行示例为`python demo/training_callback_cpu.py`。双rank通信和步骤门控由调用方保留，不由这个回调自动创建。

源码候选0.3.0.dev3：在dev2基础上，为固定公共训练入口增加真实模型身份采集和schema 3审核。当前CLI使用已核对哈希的device-context昇腾双进程脚本。0.2.0历史三路双进程验收见协调仓1020报告；0.3.0.dev0算子/模型结果见1023报告，最终步骤门控见1028报告。dev3公共入口结果见协调仓《公共训练入口模型审核接入-20261104》，发布与构建身份见package.lock.json。发布说明见[RELEASE.md](RELEASE.md)。

11-04新增入口锁定公共719de8c的proto_train_leg.py（67c53656…）及model_path.py（308109da…）；旧ecc84d…入口仍保持历史行为。新入口必须schema 3，显式DC_MODEL，实际解析目录只读挂载；读取全部模型文件内容、runtime/adapter Python源码、库版本、训练参数和确定性设置，输出workload_rankN.json再核审核。只支持本地标准Transformers模型，拒绝auto_map自定义/远程代码；不自动签发通过，不用DeepFM单卡审核代替Qwen双卡审核。模型/源码在执行期间必须冻结，内容摘要不是防恶意篡改签名。开启成功还须对应算子资格和实际调用证据。

dev0→dev2迁移：旧七字段JSON审核记录由load_records转换为ascend/npu身份；Python的Environment关键字torch_npu已改为backend_version，不兼容直接传旧关键字或读取旧同名属性。七个位置参数调用仍表示旧昇腾身份。处理旧环境字典时使用records.environment_from_record，不能直接Environment(**旧字典)。P800必须显式给出backend=kunlunxin、device_type=cuda，不能借用昇腾资格。

11-10本地dev4新增PPU准入：集成层实测并传入backend=ppu、device_type=cuda、真实芯片名/驱动/镜像/框架/编译器/算子库内容身份，另加载PPU自己的审核。参考协调仓`cases/ppu-unary`的两单算子case；CUDA形状的接口不意味着可复用昆仑芯或NVIDIA记录。固定双rankCLI保持原范围。

这是Python源码/wheel交付，不是新镜像。提供PyTorch eager下SiLU、sigmoid、tanh的实验接入与执行前原生保留，本地dev4增加ReLU候选；不包含内核，不证明完整三级回退。SDPA暂属协调仓候选评估，尚未接入本包配置。
本地CPU验证使用已有Python≥3.10、torch、setuptools、wheel及pip，不联网安装依赖，不替换厂商torch。
镜像基线及标准容器demo保留在runtime-team的dev/framework-adapter/cases/；昇腾官方、训练v3补包、昆仑芯及PPU各使用对应case。精确成功/失败组合以STATUS及日期报告为准，CPU控制和硬件验证分开记录。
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
sigmoid/tanh反向使用保存的输出；SiLU/ReLU反向使用保存的输入。ReLU反向对应`threshold_backward(grad, input, 0)`。支持torch/F函数以及sigmoid/tanh/ReLU的Tensor方法入口，均不包含原地变体或任意ATen调用。ReLU非有限输入保持原生或严格拒绝；非有限反向梯度停止。默认模式下未启用的算子及不支持的输入保持原生；严格目标模式拒绝所选算子的不合格调用。事件含operator/backend/stage/reason。

硬件回归入口、镜像ID、模型及设备需求见完整runtime-team仓的dev/framework-adapter/cases/ascend-train-v3/README.md（本CPU交付包不复制容器基座或模型）；没有协调空卡和批准资格时不得将本地PASS写成NPU PASS。

## 安装后的训练入口

11-06本地dev4增加[补包环境身份](docs/补包环境身份.md)。训练v3修复配置需把已校验的cann-shmem 1.6.0 wheel只读挂入容器，并设置`FLAGRT_CANN_SHMEM_WHEEL`。启动前核版本、wheel SHA和实际安装文件；旧镜像失败拦截保留，修复环境另做算子/模型审核。无补包的历史环境保持旧身份格式。

在已核准的NPU环境安装wheel（使用--no-deps，不覆盖厂商torch）后，准备DC_ROOT、DC_BACKEND=ascend、DC_DIST_BT=hccl、DC_MODEL、DC_OUT_DIR及MAX_STEPS/BATCH/SEQ/LR；环境身份仍须由容器启动器核实，FLAGRT_VERIFIED_IMAGE_ID不能随意填写。

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 \
  --module flagrt_adapter.train_cli --config /绝对路径/on.json
```

`python -m flagrt_adapter.train_cli --help`或`flagrt-adapter-train --help`可在无卡环境检查入口。不能直接用单进程命令代替torchrun训练。

包外配置保留在demo/training-configs，off/on/unqualified三例不默认签发资格。on.json中的/records路径是容器示例，使用方须指向已审核记录及其原始证据。包不包含模型、runtime、FlagGems、编译器或凭证。

已有训练代码也可调用`load_config`和`execute_training`。传入`validate`回调时，上游判据必须通过才能写PASS；不传时报告明确标为scope-only。CLI已接入上游TRAIN_LEG_PASS检查，仍须由集成汇总检查真实内核计数。此接口依然受eager独占作用域、一阶梯度等限制。

## 启动语义

schema 1保持兼容；schema 2可增加布尔字段`require_target`。默认false允许合法的无资格输入保留原生；true要求所有声明的dtype/shape通过前反向资格，运行中遇到不合格调用即停止，训练结束还检查每个所选算子前反向命中。没有命中不能算目标通过。

schema 3另要求`workload_reviews`（相对配置的审核JSON路径，或null）。集成层使用`measured_workload`从实际模型文件、训练条件、算子组合生成身份，传给`prepare_policies(..., workload=identity)`或`execute_training(..., workload=identity)`。缺身份/匹配审核返回workload_unverified，已失败/撤销返回workload_denied；严格模式抛TargetBlocked并携带startup报告。模型批准仍需匹配单算子资格。dev3公共入口CLI已提供身份采集；P800集成case提供另一种集成参考。

关闭开关不需要FlagGems。缺少可选包或已知不兼容时，允许降级模式可在原生环境继续；严格模式返回BLOCKED。原生运行时故障、损坏配置/证据、已经发生的导入或执行异常均停止，不能catch后盲目原生重试。导入失败可能已改变进程状态，须重启worker处理。

源码安装核对干净Git工作树；无Git的预装包使用`package-sha256:…`内容身份，需要独立审核记录。仅有相同版本号不视为相同资格。身份采集不自动颁发passed。

## embedding实验接口（本地dev4）

`flagrt_adapter.embedding.EmbeddingAdapter(policy, environment, runtime, gems)`是独立作用域入口，拦截`F.embedding`（含`nn.Embedding`），通过FlagGems公开函数调用前反向。`EmbeddingPolicy`默认关闭；`EmbeddingSignature`同时声明权重形状/精度及索引形状/类型，`load_embedding_records`核验独立`embedding-dense-no-padding-v1`审核文件及证据SHA。只接受FP32二维权重、int64二维索引和无padding/重归一化/频次缩放/稀疏梯度的契约。高阶和非有限梯度停止；普通strided梯度视图值不变地连续化，并计入`gradient_copies`。

本接口不修改全局embedding dispatcher，也不接受旧一元算子的shape记录。11-11本地dev4新增schema4，统一脚本及训练回调已接受该配置；`FrameworkAdapter(policies, environment, runtime, gems)`在同一作用域内分派一元算子和embedding。独立`EmbeddingAdapter`兼容接口保留。协调仓`embedding-config` case维护模型回归；调用方不得绕过模型审核将单算子资格当作模型通过。

schema4保留schema3的模型审核要求，并增加`embedding_records`（相对配置的独立算子审核JSON路径或null），此字段与embedding配置同时出现。示例：

```json
{
  "schema": 4,
  "enabled": false,
  "operators": {
    "embedding": {"signatures": [
      {"weight_shape": [3850, 16], "indices_shape": [32, 5],
       "weight_dtype": "torch.float32", "indices_dtype": "torch.int64"},
      {"weight_shape": [3850, 1], "indices_shape": [32, 5],
       "weight_dtype": "torch.float32", "indices_dtype": "torch.int64"}
    ]}
  },
  "records": null,
  "embedding_records": null,
  "workload_reviews": null,
  "require_target": false
}
```

资格按权重、索引、类型、环境精确匹配；新增算子或签名需重新审核模型身份。其他一元算子仍用`shapes/dtypes`和`records`，可与embedding并列配置。关闭模式不加载资格文件；启用但缺模型审核保留原生；`require_target=true`遇到缺审核/缺资格在训练前拒绝。报告统一给出逐算子前反向计数、原因和`embedding_gradient_copies`。单独解析配置仍不导入torch。

## 单机双rank步骤门控候选（2026-10-28）

自0.3.0.dev0起训练CLI默认启用`step_guard`，dev2保留该机制；仅支持已锁定的device-context入口、一个主机/两个local rank、每步一次Tensor.backward和AdamW.step。使用DC_OUT_DIR下独立的step-control目录和torchrun唯一run ID；只支持两个worker都能访问的本机文件系统，不宣称跨主机/NFS适用。

反向完成并同步设备后，两rank共同通过backward门；梯度通信完成并同步设备后，再共同通过update门，才允许调用优化器。异常发布独立ABORT文件，对端检查到即抛错；缺rank等待30秒后失败。目录/marker禁止复用，不改公共源码和算子，不自动重试。此设计不提供优化器释放后的原子回滚，不能解决所有进程/设备硬故障。CPU控制与NPU验证状态分别以日期报告为准；同版本候选有不同wheel哈希，必须锁定具体产物。
