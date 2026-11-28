# GSTRIDE 步态跌倒者识别原型

本仓库当前实现基于 GSTRIDE 官方步态参数的传感器核心原型，识别“步态测试前一年内自报发生过跌倒”的参与者。

这是回顾性跌倒者识别研究，不是未来跌倒预测、骨折风险预测、骨质疏松诊断或临床筛查工具。

## 当前范围

阶段 1 使用公开 GSTRIDE v1.0 数据集验证传感器特征管线。模型固定使用六项步态特征：步速、步频、跨步长、双支撑比例、摆动/支撑比、步态时间变异度，字段和单位见 [数据接口](docs/interfaces/gstride_fall_v1.md)。

数据来自 [Zenodo 记录 8003441](https://zenodo.org/records/8003441)，DOI 为 `10.5281/zenodo.8003441`，许可证为 CC BY 4.0。当前版本 `gstride_fall_v1` 有 163 名参与者，标签为测试前一年自报跌倒史（86 阳性、77 阴性）。

阶段 2 只有在获得合规医院数据、伦理审批和纵向结局后，才会建立新数据版本来评估 BMD、临床变量与传感器特征的真实融合。现阶段不报告或暗示 BMD 融合性能。

## 成员 A 与成员 B

- 成员 A：数据构建、质量报告、参与者级 60/20/20 切分、逻辑回归和随机森林基线。
- 成员 B：配置驱动训练/评估、输入版本和字段校验、验证集阈值、校准与阈值影响分析、错误案例、解释性输出、轻量推理，以及早期/晚期/混合融合接口。
- 融合接口只用无标签 fixture 验证输入、权重和缺失模态策略；不是真实多模态训练或性能实验。

固定测试集只有 33 人，性能数字仅用于原型管线审计，不能视为临床性能或外部验证证据。

| 模型 | 测试 AUROC | 测试 AUPRC | 敏感度 | 特异度 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| 逻辑回归 | 0.7868 | 0.7771 | 0.8824 | 0.6250 | 0.2037 |
| 随机森林 | 0.7868 | 0.8030 | 0.8235 | 0.7500 | 0.1840 |

## 概率输出与展示分级

模型接收六项 GSTRIDE 步态参数后，返回 `predicted_probability`（0--1）及等价的 `predicted_probability_percent`（0%--100%）。系统按**未经四舍五入的原始概率**固定展示为三级：低风险为 `< 30%`，中风险为 `30%--70%`（含 30% 和 70%），高风险为 `> 70%`；同时返回 `risk_level`（`low`、`medium`、`high`）和 `risk_level_display`（低风险、中风险、高风险）。

该分级是当前研究原型的展示规则。模型标签和概率只针对“步态测试前一年内自报发生过跌倒”的回顾性任务，不能解释为临床验证的未来跌倒、骨折或骨质疏松风险。`predicted_label` 仍由模型发布包中验证集选定的 `decision_threshold` 产生，和三级展示分级不是同一规则。

## 模型发布与新数据推理

模型只应使用已批准的历史 GSTRIDE 数据训练一次并生成固定发布包；后续用户新数据只能加载该发布包进行评分，不得参与重新训练、插补器/标准化器拟合、阈值选择、校准或性能指标更新。当前仓库已提供发布包目录 `artifacts/model_releases/gstride_fall_v1_random_forest_full_historical/`，其中包含 `model.joblib` 和带 SHA-256 校验的 `manifest.json`。

首次生成或有意更新模型版本时运行：

```powershell
D:/python-3.12.8/python.exe scripts/release_gstride_fall_model.py
```

之后对一条或多条新记录评分时，只运行：

```powershell
D:/python-3.12.8/python.exe scripts/score_gstride_fall_release.py --release-dir artifacts/model_releases/gstride_fall_v1_random_forest_full_historical --input-json new_record.json --output reports/new_record_score.json
```

批量评分可将 `--input-json` 换为 `--input-csv path/to/records.csv`。评分命令不会读取历史标签来训练模型，也不会修改发布包或现有评估指标。完整字段要求、发布包校验和异常处理见 [固定模型发布与推理说明](docs/deployment/model_release_and_inference_v1.md)。

每条 JSON 评分结果还包含 `feature_contributions`，用于前端绘制六项特征的正/负贡献横向条形图。该数组按特征契约顺序返回，每项包含中文名称、单位、输入值、带符号的概率贡献、百分比贡献和 `direction`。`feature_contribution_baseline_probability` 加上六项贡献可在浮点误差内复原 `predicted_probability`。CSV 没有嵌套数组类型，因此评分脚本将同一内容写入 `feature_contributions_json` 列；前端应优先使用 JSON 输出。

贡献值是当前封版模型的局部解释，不是特征的因果效应，也不是临床风险变化。详情见 [GSTRIDE v1 接口契约](docs/interfaces/gstride_fall_v1.md)。

## 复现

需要 Python 3.11+，并安装 `pandas`、`numpy` 和 `scikit-learn`。

```powershell
D:\anaconda3\python.exe scripts\build_gstride_fall_dataset.py
D:\anaconda3\python.exe scripts\run_gstride_fall_baseline.py
D:\anaconda3\python.exe scripts\run_member_b_analysis.py
D:\anaconda3\python.exe scripts\run_member_b_gstride_workflow.py
D:\anaconda3\python.exe scripts\run_member_b_fusion_fixture.py
D:\anaconda3\python.exe -m unittest discover -s tests
```

成员 B 正式单模态产物位于 `reports/member_b/`。`gstride_fall_v1_member_b_workflow.json` 包含配置哈希、测试集指标、校准、阈值影响、推理示例和融合未运行原因；`member_b_fusion_fixture_v1_smoke.json` 只记录融合接口 smoke test，不含标签或性能指标。

## 主要文档

- [数据与特征接口](docs/interfaces/gstride_fall_v1.md)
- [成员 B 推理与融合接口](docs/interfaces/member_b_inference_fusion_v1.md)
- [GSTRIDE 基线实验](docs/experiments/gstride_fall_v1.md)
- [成员 B 实验与模型比较](docs/experiments/member_b_gstride_fall_v1.md)
- [成员 B 集成审计](docs/experiments/member_b_integration_audit.md)
- [成员 B 执行日志](docs/experiments/member_b_execution_log.md)
- [模型卡](docs/model_cards/gstride_fall_v1.md)
- [IMU 接入与使用说明](docs/deployment/imu_integration_and_use_v1.md)
- [固定模型发布与推理说明](docs/deployment/model_release_and_inference_v1.md)

## 研究边界

标签来自既往自报，样本量小且缺少外部验证与临床协变量。不得将任何模型输出用于诊断、治疗、分诊、骨质疏松判断、骨折风险判断或未来跌倒风险判断。

## 前端评估工作台

`frontend/` 提供六项步态参数录入、真实模型评分和贡献解释图，首页另有独立的文件分析入口。上传文件由后端解析并返回展示结果；当前支持 CSV / JSON 参数文件，接口见 [文件分析契约](docs/interfaces/file_analysis_v1.md)。运行步骤见 [前端说明](frontend/README.md) 与 [API 说明](api/README.md)。当前以项目演示为范围，不包含设备接入、历史保存和报告导出。

### 如何打开前端

1. 在仓库根目录启动 API 服务。具体环境准备和模型生成步骤见 [API 说明](api/README.md)。
2. 另开一个终端，在仓库根目录执行：

   ```powershell
   cd frontend
   npm ci
   npm run dev
   ```

3. 在浏览器打开 `http://127.0.0.1:5173`。

前端通过 Vite 将 `/api` 请求转发到本机的 `8000` 端口，因此 API 服务和前端开发服务需要同时运行。首次启动只需执行一次 `npm ci`；之后进入 `frontend` 目录运行 `npm run dev` 即可。更多前端功能范围和生产构建说明见 [frontend/README.md](frontend/README.md)。

GitHub Actions 会自动部署、初始化固定模型、申请和续期公网 IP 的 HTTPS 证书。部署验收成功后打开 `https://服务器公网IP` 即可使用原评估界面和文件上传，无需访问码或手工配置服务器文件，见 [部署说明](docs/deployment/github_actions_server.md)。
