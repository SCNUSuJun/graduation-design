# AIS 轨迹预测可视化平台终极实现方案报告

> **文档状态**：本文为**实现方案与详细设计（蓝图）**。若仓库中尚未落地 `files/platform/` 及下文所述导出脚本，则相关路径与模块为**目标形态**；交付与验收以 `files/` 下 Python 源码及 `files/outputs/` 实际产物为最高依据。  
> **项目定稿（单一叙事、优先阅读）**：[AIS轨迹预测可视化平台_实现方案_项目定稿.md](AIS轨迹预测可视化平台_实现方案_项目定稿.md)。  
> **权威来源顺序**：代码与运行产物 → [AI_轨迹展示平台_项目规格书.md](AI_轨迹展示平台_项目规格书.md) → [AIS轨迹预测可视化平台_实现方案_项目定稿.md](AIS轨迹预测可视化平台_实现方案_项目定稿.md) → 本文（研判过程与第六轮详表）。  
> **评估产物前提**：`files/outputs/evaluation/evaluation_summary.json` 与 `evaluation_results.json` 须在成功执行 `python -u run_pipeline.py --mode full` 或 `--mode eval` 后生成；若仅在某次归档目录中存在上述文件，平台开发应以该 run 根路径为准。  
> **阅读说明**：第一至五轮为对多份外部方案材料的解构、差异与裁决摘要；**可执行的终局设计与数据契约以第六轮起及下文「数据接口完整规范」为准。**

## 综合六轮深度研判

---

# 第一轮：原始材料解构与清单化

本轮对五份方案文档（以下分别简称文档A至E）逐维度进行忠实提取。文档A为"基于现有AIS轨迹预测项目的Streamlit可视化平台搭建方案报告"，文档B为"AIS轨迹预测可视化平台搭建方案"，文档C为"船舶轨迹预测与双层聚类模型Streamlit可视化平台搭建与工程落地详尽报告"，文档D为"可视化平台整体架构"，文档E为英文版"Building a Streamlit AIS trajectory prediction platform"。

## 1.1 整体架构风格

文档A提出四层架构，自下而上依次为离线算法层、展示适配导出层、Streamlit应用层、部署与运维层。其核心主张是平台不应直接连接原始产物，而应通过一层"展示适配导出层"生成面向前端消费的中间产物（如windows.parquet、training_curves.parquet、cluster_catalog.parquet），再由Streamlit读取这些专用展示数据集。文档A明确反对首版做前后端分离，反对重写算法管线，强调"读取产物为主、可选在线推断为辅"。

文档B提出四层架构，分别为数据处理与存储层、数据接口层、业务逻辑层、用户界面层。其数据接口层封装了data_loader.py、predictor.py、metrics.py、map_utils.py四个模块。与文档A不同的是，文档B将在线推断（predictor.py调用_route_trajectory和predict_single_window_gru）作为核心功能而非可选功能。其展示数据格式偏好GeoJSON而非Parquet。

文档C提出的架构与文档B类似但表述更为复杂，分为数据与持久化层、核心计算管线执行层、状态与交互管理层、前端异构渲染层。其独特之处在于引入了"核心计算管线执行层"的概念，主张将 run_pipeline.py 与文件头 §49.1–§49.20 一致的管线步骤（共 20 个编号段，含 11.5）转化为可通过前端按钮触发的异步任务引擎，通过子进程加守护线程实现长时任务的非阻塞执行。该方案还引入了GeoPandas作为空间数据运算层。

文档D架构最为简洁，仅分前端Streamlit应用与后端数据处理模块两层，主张直接在页面中调用chapter1至chapter4的pipeline函数，如点击按钮触发run_preprocessing_pipeline()、run_clustering_pipeline()等。未设独立的数据接口层或展示适配层。

文档E侧重技术选型评估而非架构设计，提出以pydeck为地图引擎、Plotly为图表引擎、st.cache_resource加载PyTorch模型、st.navigation管理多页路由的技术组合。其架构隐含为标准的src目录结构：app_pages存放页面、src存放数据加载与推理模块、models和data为产物目录。文档E独特地提出了ONNX Runtime转换以优化推理延迟的建议。

## 1.2 文件组织结构

文档A建议在现有files目录下新增platform子目录，结构为platform/app.py作为入口，下设core（bootstrap.py、settings.py、types.py、constants.py）、repos（run_repo.py、windows_repo.py、model_repo.py、diagnostics_repo.py）、services（manifest_service.py、export_service.py、routing_service.py、inference_service.py、metrics_service.py、archive_service.py、diagnostics_service.py）、components（sidebar.py、kpi_cards.py、map_panel.py、cluster_panel.py、training_panel.py、tables.py）、pages（01至08共八个页面）、scripts（五个导出与验证脚本）。另有.streamlit/config.toml和requirements-platform.txt。平台目录放在files/platform/的理由是可通过bootstrap.py将files/根加入sys.path，直接import config和chapter模块，无需包重构。

文档B建议新建独立的streamlit_app目录，包含app.py入口、pages子目录（Map.py、Metrics.py、Clusters.py、DataExplorer.py四个页面）、data子目录（存放从outputs复制的展示数据）、models子目录（存放模型权重和scaler的副本）、src子目录（data_loader.py、predictor.py、map_utils.py、metrics.py、utils.py）、scripts子目录（export_windows.py）。该方案将展示数据从原始outputs目录复制到平台自身的data目录。

文档C建议在项目根目录下新增dashboard_ui目录，含app.py、requirements_ui.txt、assets子目录（favicon和CSS）、pages子目录（01_preprocessing.py、02_clustering.py、03_training.py、04_evaluation.py四个页面，严格对应四个chapter）。该方案的目录结构最为简洁，但未设独立的数据接口层模块或服务层模块。

文档D建议在项目根目录下直接放置app.py和pages目录（1_预处理.py、2_聚类.py、3_训练.py、4_评估.py、5_轨迹可视化.py），与chapter模块同级。这是最扁平的组织方式，无独立的src或services层。

文档E建议建立独立的maritime-dashboard目录，含.streamlit配置目录、app_pages页面目录（dashboard.py、trajectory_viewer.py、prediction.py、cluster_analysis.py、model_comparison.py五个页面）、src模块目录（config.py、data_loader.py、model_inference.py、visualization.py、utils.py）、models和data产物目录、streamlit_app.py入口文件、requirements.txt和Dockerfile。

## 1.3 核心功能模块划分

文档A划分八个页面：总览、轨迹地图、簇与路由、训练监控、评估报告、产物诊断、导出与归档、在线推断（可选）。另设七个服务模块和四个仓库模块。文档A独有的功能包括：产物诊断页（检查缺失文件和异常run）、导出与归档页（触发sidecar导出和归档操作）、manifest.json驱动的run选择器。

文档B划分四个页面：地图页、指标页、簇信息页、数据浏览页。功能相对集中，将训练曲线展示整合到指标页而非独立页面。

文档C划分四个页面，严格对应管线四阶段：预处理质量漏斗、双层聚类特征探索、GRU训练动态监控、空间误差逆向反演与多基线验证。文档C独有的功能包括：预处理漏斗图展示数据清洗流失率、PCA三维散点图展示聚类特征空间、Teacher Forcing退化动态流监测、管线任务调度器（通过前端触发pipeline子进程）。

文档D划分五个页面：预处理、聚类、训练、评估、轨迹可视化。与文档C类似对应管线四阶段，但额外独立出轨迹可视化页面。

文档E划分五个页面：Dashboard总览、Trajectories轨迹查看器、Prediction推理页、Clusters聚类分析、Model Comparison模型对比。其中Model Comparison为独有的并排对比功能。

## 1.4 数据流与接口设计

文档A的数据流设计最为详尽。其核心主张是现有evaluation_results.json不包含逐窗口几何坐标序列，因此必须新增一层sidecar导出。具体为：通过export_windows_dataset.py脚本利用chapter3和chapter4的真实逻辑重新生成windows.parquet，schema包含run_id、split、traj_id、mmsi、window_index、时间戳、coarse_id、fine_id、model_key、scaler_key、route类型、各种距离阈值、ade_window_nm、fde_window_nm、error_seq_nm、hist_coords、pred_coords、gt_coords等字段。同时生成manifest.json记录run元信息、training_curves.parquet汇总训练曲线、cluster_catalog.parquet汇总聚类元数据。所有展示数据集归档到outputs_archive/run_id/visualization/目录。

文档B的数据流较为简单。通过export_windows.py导出GeoJSON FeatureCollection，每个Feature包含GeometryCollection（三条LineString分别为历史、预测、真值）和properties（traj_id、window_index、model_key）。脚本逻辑为遍历测试集轨迹、滑动窗口、调用_route_trajectory确定model_key、调用predict_single_window_gru生成预测、构建GeoJSON Feature。

文档C未提出独立的展示数据导出方案，而是主张通过前端直接调用底层函数实时生成数据。其数据接口依赖直接读取outputs目录下的产物文件（Parquet、JSON、npy、memmap）。

文档D同样未提出独立的展示数据导出方案，主张通过页面按钮触发pipeline函数、然后读取pipeline输出文件进行展示。

文档E未详细展开数据接口设计，但提到了Parquet优于CSV、cache_data缓存DataFrame读取、cache_resource缓存模型加载等策略。

## 1.5 技术选型

五份文档在以下方面达成一致：Streamlit作为UI框架、pydeck作为首选地图库、PyTorch作为模型运行时。分歧点如下。

图表库方面：文档A选Plotly，文档B选Altair或Plotly，文档C选Plotly Express，文档D选Streamlit内置图表（st.line_chart）或Altair，文档E选Plotly。

数据查询引擎方面：文档A建议DuckDB为主查Parquet、Polars为辅用于ETL。其他四份文档均直接使用Pandas。

空间数据处理方面：文档C引入GeoPandas加PyProj，其余文档仅使用PyProj或直接复用底层Transformer。

多页路由方面：文档A、C、E使用st.navigation加st.Page新API，文档D使用sidebar radio模拟页面切换的旧模式。

推理优化方面：文档E独特提出ONNX Runtime转换方案，其余文档均维持PyTorch原生推理。

部署方面：文档A提供Docker和docker-compose配置，Python 3.11-slim基础镜像。文档C强调libspatialindex-dev和gdal依赖的安装必要性。文档E提出多阶段Docker构建（builder加runtime）、Health Check、Nginx WebSocket反代，以及Hugging Face Spaces作为备选托管方案。文档B和D仅提供基础Docker配置。

依赖版本方面：各原始方案文档对 Streamlit/pandas 等版本约束不一（例如某稿曾写窄区间 Streamlit 版本）；**本仓库终局以 `requirements-platform.txt` 锁定并经 `pip freeze` 复现为准**，勿仅依据旧稿中的数字。

## 1.6 关键实现逻辑

文档A在缓存策略上最为详尽：st.cache_data用于所有数据读取（evaluation_summary.json、windows.parquet等），st.cache_resource用于PyTorch模型、pyproj.Transformer、DuckDB连接工厂。明确要求模型加载后必须调用model.eval()、不做可变写操作、多用户场景加锁。windows_repo.py通过DuckDB直接查询Parquet实现列裁剪和条件过滤。轨迹地图页通过PathLayer分别渲染历史（蓝色）、预测（橙色）、真值（绿色）三条路径。

文档B的predictor.py封装了route_and_predict函数和compute_error函数，前者接收历史窗口DataFrame、调用_route_trajectory确定模型、调用predict_single_window_gru生成预测，后者计算Haversine ADE/FDE。地图页通过GeoJSON过滤和多个LineLayer实现。

文档C在管线触发方面给出了subprocess.Popen加threading的实现模式：trigger_background_pipeline函数启动子进程运行run_pipeline.py、流式捕获stdout推入session_state日志栈、前端通过st.status容器轮询显示最近15行日志。聚类探索模块中实现了Plotly三维散点图展示PCA主成分、SSPD距离矩阵热力图切片、按样本质量分级（75分位数、95分位数）参数化轨迹线宽。

文档D在实现逻辑上最为简单直接：每个页面通过st.button触发对应chapter的pipeline函数，完成后用st.dataframe显示结果、st.metric显示指标、st.line_chart显示训练曲线。

文档E在性能优化方面给出了独特建议：Douglas-Peucker简化（tolerance=0.001）可减少80至90%的点数、视口过滤仅加载可见轨迹、缩放自适应细节层次、ONNX Runtime减少20至40%推理延迟。在颜色编码方面建议按聚类ID使用tab20调色板、按预测误差使用绿到红的连续映射。

## 1.7 部署策略

文档A：本地venv、Docker（python:3.11-slim）、docker-compose（挂载outputs和outputs_archive卷）、Nginx反代加Basic Auth用于导师演示。

文档B：本地venv、Docker（python:3.10-slim）、FastAPI后端推断服务（可选）。

文档C：强制Docker、debian:bookworm-slim或python:3.10-slim、必须安装libspatialindex-dev gdal-bin libgdal-dev、必须注入OMP_NUM_THREADS=1环境变量、数据卷挂载而非打入镜像。

文档D：仅本地运行，streamlit run app.py，无Docker方案。

文档E：多阶段Docker构建（builder阶段安装编译依赖、runtime阶段仅保留运行库）、Health Check、Nginx WebSocket配置、Hugging Face Spaces备选（2vCPU加16GB RAM）、Streamlit Community Cloud（2核加2.7GB RAM限制需CPU-only PyTorch）。

## 1.8 开发路线图

文档A分五个Phase：Phase 0补齐展示数据层（archive脚本、export脚本、manifest）；Phase 1总览加训练监控加评估报告；Phase 2轨迹地图加簇与路由；Phase 3产物诊断加导出归档；Phase 4在线推断（可选）。未给出时间估计。

文档B分五个阶段：数据准备与指标可视化、窗口轨迹导出与地图绘制、模型路由与动态推断、簇信息与数据浏览、性能优化与用户反馈。未给出时间估计。

文档C分四个Sprint共八周：第1至2周物理基建与预处理通道映射、第3至4周多维高阶聚类空间降维交互、第5至6周GRU演进监控台与基线对标体系反演、第7至8周压测加固与容器化封装。

文档D分八个步骤：环境准备与原型搭建、数据读取与预览、地图轨迹可视化、聚类结果展示、模型训练与曲线、评估指标展示、界面优化与缓存、文档和发布。未给出时间估计。

文档E未给出开发路线图。

---

# 第二轮：方案间差异识别与冲突分析

## 2.1 共识点

所有文档均采用或推荐以下做法。第一，Streamlit作为UI框架，多页面应用架构。第二，pydeck（基于deck.gl的WebGL渲染）作为首选地图库，使用PathLayer绘制轨迹折线。第三，轨迹绘制需区分三种路径（历史、预测、真值）并用不同颜色标识。第四，直接复用现有Python模块（config.py、chapter1至chapter4）而非重写。第五，evaluation_summary.json直接驱动总览指标看板。第六，training_log_*.json驱动训练曲线展示。第七，st.cache_data用于缓存数据读取，st.cache_resource用于缓存模型加载。第八，st.session_state用于跨页面状态管理。第九，坐标反投影必须完全复用底层pyproj Transformer实例。第十，首版以本地部署为主，Docker容器化作为进阶部署方案。

## 2.2 分歧点与互斥选择

**分歧一：是否需要独立的展示适配导出层。** 文档A和文档B主张必须新增一层展示数据导出（文档A生成windows.parquet、文档B生成windows.geojson），理由是现有evaluation_results.json不包含逐窗口几何坐标序列。文档C和文档D未提出此设计，而是主张直接从原始产物读取或通过前端实时调用推理函数生成数据。根本矛盾在于：是预计算展示数据还是实时计算展示数据。

**分歧二：展示数据格式选择Parquet还是GeoJSON。** 文档A坚持Parquet（配合DuckDB查询引擎实现列裁剪和谓词下推），文档B倾向GeoJSON（利用其原生地理语义和前端生态兼容性）。根本矛盾在于查询性能与数据语义的取舍——Parquet适合大规模过滤查询，GeoJSON适合直接供地图组件消费。

**分歧三：数据查询引擎选择。** 文档A引入DuckDB直接查Parquet，其余四份文档使用Pandas。根本矛盾在于引入新依赖的收益是否大于复杂度增加。

**分歧四：图表库选择。** 文档A、C、E选Plotly，文档B和D偏向Altair。根本矛盾在于交互丰富度（Plotly）与声明式简洁性（Altair）的偏好差异。

**分歧五：是否从前端触发pipeline执行。** 文档C和文档D主张在页面中提供"运行管线"按钮直接触发chapter1至chapter4的pipeline函数。文档A明确反对此做法，主张平台应建立在既有产物之上，不负责触发训练或预处理。文档E未涉及此问题。根本矛盾在于：平台定位是"展示已有产物的看板"还是"端到端的管线控制台"。

**分歧六：多页路由实现方式。** 文档A、C、E使用st.navigation加st.Page新API实现标准化多页路由。文档D使用sidebar radio模拟页面切换。文档B使用st.sidebar作为导航菜单但未明确是新API还是旧模式。根本矛盾在于是否采用Streamlit官方推荐的最新多页标准。

**分歧七：平台目录位置。** 文档A放在files/platform/（与chapter模块同级的子目录），文档B放在独立的streamlit_app/目录，文档C放在独立的dashboard_ui/目录，文档D放在项目根目录与chapter同级，文档E放在独立的maritime-dashboard/目录。根本矛盾在于如何平衡模块导入便利性与代码隔离性。

**分歧八：是否引入GeoPandas。** 文档C引入GeoPandas用于空间矢量操作，其余文档仅使用pyproj。根本矛盾在于GeoPandas带来的空间操作便利是否值得引入其复杂的C库依赖链（libspatialindex、GEOS、GDAL）。

**分歧九：是否考虑ONNX Runtime转换。** 文档E建议将PyTorch模型转为ONNX以减少20至40%推理延迟并缩小部署包。文档A明确反对首版做ONNX转换，理由是推理前后有大量路由、scaler、inverse_chain逻辑无法用ONNX覆盖。根本矛盾在于优化的收益是否覆盖了转换的额外工程成本。

**分歧十：页面功能范围差异。** 文档A设八个页面（含诊断和归档），文档B设四个页面，文档C设四个页面（对应四章），文档D设五个页面，文档E设五个页面。根本矛盾在于功能的广度与首版交付效率之间的平衡。

## 2.3 空白与遗漏

**文档A独有而其他忽视的关键细节。** 第一，manifest.json的设计，用于run选择器和多run归档对比。第二，产物诊断页用于发现缺失文件和异常run。第三，windows.parquet 中 **route** 展示字段（由 `model_key` 派生的 expert / coarse_global / cv_fallback 语义，见下文 Schema 说明）对路由可解释性的支撑。第四，（历史方案曾关注）config 完整性；**当前仓库** [files/config.py](files/config.py) 已定义 `EARLY_STOP_PATIENCE`、`D_H_TINY` 等字段，平台侧应只读使用 `CFG`。第五，DuckDB的Parquet pushdown查询对大规模窗口筛选的性能优势。

**文档C独有而其他忽视的关键细节。** 第一，OMP_NUM_THREADS=1环境变量注入防止BLAS多线程竞争。第二，numpy.memmap对SSPD大矩阵的磁盘映射读取策略。第三，SSPD距离矩阵热力图切片的毫秒级响应设计。第四，按样本质量分级（75分位、95分位）参数化轨迹渲染线宽。

**文档E独有而其他忽视的关键细节。** 第一，Douglas-Peucker轨迹简化用于大数据量下的渲染优化。第二，pydeck每页最多约8个WebGL上下文的浏览器限制。第三，多阶段Docker构建分离编译依赖和运行依赖。第四，Nginx必须配置WebSocket proxy才能支持Streamlit交互。第五，always_xy=True在pyproj中防止坐标轴顺序错误的关键提醒。

**所有文档均未充分展开的盲区。** 第一，错误处理和日志策略：无任何文档给出统一的异常捕获、日志格式、日志级别控制方案。第二，数据质量异常防御：对NaN、Inf、空轨迹、模型输出发散等异常场景，仅文档C提及nonfinite_ratio但未给出系统性防御方案。第三，Streamlit rerun机制下的内存泄漏风险：文档C提及但未给出具体诊断清理方案。第四，配置热更新：所有文档均假设config.py为静态加载，未考虑运行时动态切换run路径或参数的需求。第五，测试策略：无任何文档提出单元测试、集成测试、端到端测试方案。第六，国际化与无障碍：所有文档均假设中文界面但未设计语言切换机制。

---

# 第三轮：方案质量深度评估与优劣研判

## 3.1 分歧一裁定：必须预计算展示数据层

文档A和文档B的主张胜出，文档C和文档D的实时计算方案败出。理由如下。从工程可行性看，现有evaluation_results.json确实不包含逐窗口的经纬度坐标序列，这是已验证的事实——chapter4_evaluation.py的输出结构中存储的是聚合统计量而非逐点几何数据。若地图页面要绘制"历史L_IN步加预测L_OUT步加真值"三条折线，必须有窗口级坐标数据。文档C和D依赖前端实时调用推理函数生成这些坐标，但每次页面rerun都触发模型推理、inverse_chain、坐标反投影的完整计算链路，在数万个测试窗口的规模下性能不可接受。从可维护性看，预计算方案使平台逻辑与算法逻辑解耦——导出脚本运行一次生成稳定的展示数据集，此后平台代码无需理解推理逻辑、路由逻辑或反归一化逻辑，大幅降低维护复杂度。从学术项目适配性看，毕业论文展示场景下，离线预计算展示数据再上台演示是最稳妥的方式，避免了现场推理可能出现的超时或异常。

## 3.2 分歧二裁定：Parquet胜出，GeoJSON仅作可选导出格式

文档A的Parquet方案胜出。理由如下。测试集窗口数可能达到数万至十万级别，每个窗口包含三条长度为10的坐标序列加数十个属性字段，以GeoJSON存储将产生数百MB的JSON文件，读取性能远低于Parquet的列式存储。Parquet天然支持列裁剪（只读需要的列）和谓词下推（只读满足条件的行），对于"按model_key/route/ADE区间筛选窗口"的典型查询场景效率更高。GeoJSON作为辅助格式可选导出（如windows_sample.geojson仅含采样窗口），用于外部GIS工具验证或调试。

## 3.3 分歧三裁定：首版使用Pandas即可，DuckDB为进阶优化

文档A引入DuckDB的方案在技术上优越，但对首版而言Pandas已经足够。理由如下。首版的windows.parquet规模在合理的列裁剪后（不加载完整坐标列用于统计页面）Pandas完全能够处理。引入DuckDB增加了一个依赖和一套新的查询语义，对学术项目的开发效率不利。建议首版统一使用Pandas加pyarrow读取Parquet，在性能确实成为瓶颈时（如窗口数超过50万或需要复杂聚合查询时）再引入DuckDB。

## 3.4 分歧四裁定：Plotly统一胜出

Plotly胜出Altair。理由如下。Plotly的交互能力（悬浮提示、框选放大、图例切换）对于训练曲线、ADE柱状图、聚类对比等场景明显优于Altair。Plotly的go.Scatterpolar（雷达图）和go.Heatmap（热力图）为聚类分析提供了Altair不具备的图表类型。Streamlit原生支持st.plotly_chart，集成无缝。在本项目的数据规模下，Plotly与Altair的渲染性能差异可忽略。

## 3.5 分歧五裁定：首版不从前端触发pipeline执行

文档A的主张胜出，文档C和D的管线触发方案败出。理由如下。从工程可行性看，run_pipeline.py的完整执行（尤其full模式下的SSPD矩阵计算和模型训练）耗时可达数小时，在Streamlit的rerun机制下维持长时间子进程的稳定性极难保证——Tornado事件循环的心跳超时、浏览器标签关闭导致进程孤儿、session_state在长时间轮询中的内存膨胀，都是实际工程风险。从学术项目适配性看，毕业论文的展示场景是"已经训练好的模型和已经生成好的产物的可视化平台"，而不是"一个能触发训练的全功能ML平台"。将pipeline触发作为独立的命令行操作（如已有的python run_pipeline.py --mode full），平台专注展示产物，是职责划分最清晰的方案。

## 3.6 分歧六裁定：采用st.navigation加st.Page新API

新API方案胜出。理由如下。st.navigation加st.Page是Streamlit v1.36以来官方推荐的标准多页方式，解决了旧pages/目录方式的UI闪烁和session_state意外重置问题。侧边栏radio模拟页面切换（文档D方案）在页面数超过五个时交互体验差，且无法利用URL路由实现页面深度链接。实现时选用 **Streamlit 1.36+**（含 `st.navigation` / `st.Page`）；具体小版本在添加 `requirements-platform.txt` 后以 `pip freeze` 与官方发行说明对齐，勿在文档中写死未经锁定的次版本号。

## 3.7 分歧七裁定：平台目录放在files/platform/

文档A的方案胜出。理由如下。现有chapter模块（chapter1_preprocessing.py等）平铺在files/根目录，未做package化（无__init__.py）。将平台放在files/platform/子目录，通过bootstrap.py将files/加入sys.path，即可直接import config和chapter模块，无需任何包重构——这是对现有代码零侵入的唯一方案。文档B、C、E的独立目录方案都需要解决模块导入路径问题（如通过PYTHONPATH环境变量或相对路径hack），增加了部署配置的脆弱性。文档D的根目录平铺方案虽然解决了导入问题，但平台文件与算法文件混杂不利于代码组织。

## 3.8 分歧八裁定：不引入GeoPandas

不引入GeoPandas。理由如下。本项目的空间操作仅需pyproj进行UTM到WGS84坐标反投影，这一需求已被现有代码完整覆盖（chapter4_evaluation.py中的_TRANSFORMER_FWD和_TRANSFORMER_INV）。GeoPandas引入的GEOS、GDAL、libspatialindex等C库依赖在Docker构建中会显著增加镜像体积和构建复杂度（文档C自己也承认此问题），且对本项目不提供实质性的功能增量。Shapely的Douglas-Peucker简化功能（文档E提到）可在需要时单独引入shapely而不必引入完整的GeoPandas。

## 3.9 分歧九裁定：首版不做ONNX转换

文档A的主张胜出。理由如下。本项目的推理延迟瓶颈不在GRU前向传播（单个窗口的10步GRU推理在CPU上耗时微秒级），而在推理前的路由逻辑（SSPD距离计算、medoid匹配）和推理后的反归一化加坐标反投影链路——这些逻辑无法通过ONNX覆盖。ONNX转换引入的工程成本（算子兼容性验证、自定义层处理、测试一致性）在学术项目中不划算。

## 3.10 分歧十裁定：首版六个核心页面加两个可选页面

综合文档A的全面性和学术项目的时间约束，首版实现六个核心页面：总览、轨迹地图、簇与路由、训练监控、评估报告、产物诊断。两个可选页面（导出与归档、在线推断）视时间余量决定。文档C的"预处理漏斗图"是有价值的创意，将其整合到总览页面而非独立页面。

---

# 第四轮：跨方案优质要素萃取与最优路径合成

## 4.1 从各方案萃取的最优要素

**从文档A萃取：** 四层架构设计（离线算法层、展示适配导出层、Streamlit应用层、部署层）；windows.parquet的完整schema设计及export_windows_dataset.py的生成逻辑；manifest.json驱动的run选择器与多run归档对比能力；repos层封装数据查询（windows_repo.py通过参数化查询实现窗口筛选）；services层封装业务逻辑（routing_service.py、inference_service.py、metrics_service.py）；缓存策略的精确分工（cache_data用于数据、cache_resource用于模型和Transformer）；平台目录放在files/platform/的决策；requirements-platform.txt的精确版本约束；Phase 0先补齐展示数据层的开发顺序；上线前必修项：**将 `_route_trajectory` 抽取为可复用公共函数并扩展诊断返回值**、**新增 windows.parquet 导出脚本**（`config.py` 以当前仓库为准，无需再补 `D_H_TINY` / `EARLY_STOP_PATIENCE`）。

**从文档B萃取：** predictor.py中route_and_predict函数的封装模式（接收历史窗口、返回预测坐标加model_key加误差）；compute_error函数使用haversine_nm_vectorized的接口设计；export_windows.py的滑动窗口遍历逻辑框架。

**从文档C萃取：** OMP_NUM_THREADS=1环境变量注入防止BLAS线程竞争的安全措施；numpy.memmap读取大SSPD矩阵的内存安全策略；按样本质量分级（75分位、95分位）参数化轨迹渲染线宽的可视化设计；PCA三维散点图展示聚类特征空间的交互创意；Teacher Forcing退化曲线的双Y轴展示设计；预处理漏斗图展示数据清洗流失率的展示创意；pyproj Transformer实例的全局复用策略。

**从文档E萃取：** Douglas-Peucker轨迹简化（tolerance=0.001）用于渲染优化；pydeck每页最多约8个WebGL上下文的约束规避方案；多阶段Docker构建分离编译与运行依赖；Nginx WebSocket反代配置（proxy_set_header Upgrade和Connection）；always_xy=True在pyproj中的强制使用；error_to_rgb连续误差到颜色的映射函数；`st.metric` 的 `chart_data` 参数实现KPI卡片内嵌迷你图（以所选 Streamlit 版本发行说明为准）；per-cluster雷达图使用go.Scatterpolar的方案。

## 4.2 冲突设计决策的最终裁定汇总

裁定一：展示适配导出层必须存在，核心产物为windows.parquet。裁定二：Parquet为主存储格式，GeoJSON为可选辅助导出。裁定三：首版使用Pandas加pyarrow查询，后续可选引入DuckDB。裁定四：Plotly作为统一图表库。裁定五：首版不从前端触发pipeline执行。裁定六：采用st.navigation加st.Page新API。裁定七：平台目录放在files/platform/。裁定八：不引入GeoPandas。裁定九：不做ONNX转换。裁定十：六个核心页面加两个可选页面。

## 4.3 盲区补全设计

**补全一：统一错误处理与日志策略。** 所有平台模块统一使用Python logging模块，日志器命名规范为"platform.模块名"（如platform.repos.windows_repo、platform.services.inference_service）。日志级别控制通过platform/core/settings.py中的LOG_LEVEL配置项集中管理，默认INFO。每个页面的入口处包裹try-except，捕获异常后通过st.error展示用户友好的错误消息，同时logger.exception记录完整堆栈。数据加载函数在返回空结果时使用st.warning提示而非抛出异常。

**补全二：数据质量异常防御。** windows.parquet导出脚本在生成阶段即执行以下检查：过滤ade_window_nm或fde_window_nm为NaN或Inf的窗口并记录日志；过滤hist_coords或pred_coords或gt_coords长度不等于L_IN或L_OUT的窗口；对坐标值执行边界检查（经度在负180到180之间、纬度在负90到90之间）；在manifest.json中记录被过滤的异常窗口数量和比例。平台页面在加载windows.parquet后进一步执行防御性过滤：dropna(subset=["ade_window_nm"])、检查坐标列表非空。

**补全三：Streamlit rerun机制下的内存管理。** 所有数据加载函数使用st.cache_data并设置ttl="30m"的生存时间，避免长时间运行累积过多缓存版本。对于大型DataFrame（如完整的windows.parquet），在缓存返回后立即进行列裁剪——地图页面仅保留坐标列和路由信息列，统计页面仅保留数值指标列。st.cache_resource缓存的模型对象设置validate参数为校验函数，当checkpoint文件修改时间变化时自动失效重载。

**补全四：配置管理方案。** 平台自有的可变配置（如outputs根路径、归档根路径、默认展示run_id、日志级别、地图默认中心点和缩放级别等）集中定义在platform/core/settings.py中，使用dataclass和环境变量覆盖机制（如os.environ.get("PLATFORM_LOG_LEVEL", "INFO")）。算法管线的配置继续通过from config import CFG引用，平台不修改CFG的任何字段。

**补全五：测试策略。** 在platform/tests/目录下建立最小测试套件。test_repos.py验证windows_repo.py在给定一个小型测试Parquet文件时能正确查询和过滤；test_services.py验证metrics_service.py从evaluation_summary.json正确解析出各基线指标；test_export.py验证export_windows_dataset.py在给定小规模测试数据时能生成合规的windows.parquet。使用pytest运行，在CI或本地开发时执行。

---

# 第五轮：边界条件、风险点与健壮性专项分析

## 5.1 技术风险与应对

**风险一：库版本兼容性。** PyTorch版本必须与训练环境一致，否则checkpoint加载可能失败（state_dict键名不匹配或张量格式变化）。应对方案：在 `requirements-platform.txt` 中将 `torch` 锁定为与训练环境相同的版本（通过 `pip freeze` 获取）；模型加载时使用 `weights_only=True`（PyTorch 2.6+ 推荐）并捕获 `RuntimeError` 给出版本不匹配提示。Streamlit、Plotly、pydeck 等 UI 依赖在锁定文件中写明下界，**具体次版本以实现前在干净环境中安装并跑通页面为准**；若使用 `st.metric(..., chart_data=...)` 等较新 API，须对照所选 Streamlit 版本的发行说明。pyarrow 建议 ≥15 以稳妥支持 Parquet 嵌套 list 列。

**风险二：内存溢出。** 完整的windows.parquet在十万窗口级别下可能达到数百MB（每个窗口含三个长度10的坐标列表）。应对方案：导出脚本中将hist_coords、pred_coords、gt_coords存储为pyarrow的list(list(float64))类型而非JSON字符串，减少存储和反序列化开销；页面加载时使用columns参数仅读取当前页面需要的列；统计页面根本不需要加载坐标列。若单文件仍然过大，按coarse_id分区存储为多个Parquet文件。

**风险三：模型推理超时。** 在线推断页面如果逐窗口调用predict_single_window_gru，推理本身耗时很短（毫秒级），但路由逻辑中的SSPD计算（将测试前缀与所有粗簇medoid计算SSPD距离）可能成为瓶颈。应对方案：在导出阶段将路由结果（coarse_id、fine_id、model_key、route）预计算并存入windows.parquet，在线推断页面仅对用户手动输入的新轨迹触发实时路由。预计算路由结果也为簇与路由页面提供数据，无需实时计算。

**风险四：文件路径硬编码。** 所有产物路径通过platform/core/settings.py中的OUTPUTS_ROOT和ARCHIVE_ROOT集中配置，不在任何页面或服务中硬编码路径。manifest.json中的路径字段使用相对于run根目录的相对路径，由run_repo.py在加载时解析为绝对路径。

**风险五：路由与导出脚本的契约。** 当前 `chapter4_evaluation.py` 中 `_route_trajectory` 仅返回 `(model_key, scaler_key)`，不包含粗/细簇 id、SSPD 距离等诊断信息；而 `windows.parquet` 与路由解释页需要这些字段或需在导出层由 `model_key` **派生** `route`（细簇专家 / 粗簇 global / cv 回退）。应对方案：将路由逻辑抽取为公共函数并统一返回值，或在 `export_windows_dataset.py` 内对现有返回值做显式派生与补全。**`config.py` 中 `EARLY_STOP_PATIENCE`、`D_H_TINY` 等已在当前仓库定义**，平台与导出脚本只需只读 `CFG`，无需再作为阻塞项「补字段」。

## 5.2 数据质量异常的防御性处理

**NaN和Inf防御。** 模型输出发散可能导致pred_coords中出现NaN或Inf值。export_windows_dataset.py在生成每个窗口的预测坐标后立即执行np.isfinite检查，对不通过的窗口标记route为"diverged"、将ade_window_nm和fde_window_nm设为NaN、将pred_coords设为空列表。平台地图页面在渲染前过滤掉route为"diverged"的窗口。评估报告页面统计并展示发散窗口的数量和比例（对应文档C提到的nonfinite_ratio）。

**空轨迹防御。** 测试集中可能存在轨迹长度小于L_IN加L_OUT的情况（无法构成完整窗口）。export_windows_dataset.py在遍历轨迹前先检查长度，跳过不足长度的轨迹。对于勉强满足长度但数据质量差（如大量NaN特征值）的轨迹，在构造归一化特征时捕获异常并跳过。

**坐标反投影异常。** pyproj在极端UTM坐标值下可能返回inf经纬度。应对方案：反投影后检查经度在负180到180之间、纬度在负90到90之间，否则标记为异常窗口。

**Scaler缺失防御。** 某些model_key可能因训练跳过（样本不足）而没有对应的scaler文件。export_windows_dataset.py在加载scaler时捕获FileNotFoundError，对无scaler的窗口回退到CV基线预测。

## 5.3 多用户环境下的状态管理风险

Streamlit默认每个浏览器会话拥有独立的session_state，因此多用户并发访问不会发生session_state冲突。但st.cache_resource缓存的模型对象是跨会话共享的单例，存在以下风险。第一，模型推理时若不使用torch.no_grad()上下文管理器，梯度计算图可能造成内存泄漏。应对方案：所有推理调用包裹在with torch.no_grad():块中，且模型在加载后立即调用model.eval()。第二，多个会话同时触发在线推断，共享模型的前向传播可能因GRU内部隐状态导致数据竞争（GRU是有状态的RNN）。应对方案：推理函数每次调用时在函数内部初始化隐状态（h_0），不依赖模型对象内部的持久隐状态——检查chapter3的模型实现确认Encoder.initHidden()在每次forward调用时生成新的零隐状态，因此此风险已在底层代码中自然消除。

## 5.4 失败场景的降级与恢复策略

**产物文件缺失降级。** 若某个run的某些产物文件缺失（如training_log文件不存在），对应页面不应崩溃而应优雅降级。训练监控页面在训练日志缺失时显示"该model_key无训练日志"的提示。地图页面在windows.parquet缺失时显示"请先运行展示数据导出脚本"的引导信息。总览页面在evaluation_summary.json缺失时仅展示可用的子集指标。

**Parquet文件损坏恢复。** Parquet文件可能因导出过程中断而损坏。读取时捕获pyarrow.ArrowInvalid异常，向用户显示"文件损坏，请重新运行导出脚本"的提示。

**模型加载失败降级。** 在线推断页面在模型checkpoint损坏或版本不匹配时，捕获异常后降级为CV基线预测（使用窗口最后一步位移做恒速恒向递推），并在页面上明确标注当前使用的是降级预测模式。

---

# 第六轮：终极方案深度展开与文档化

## 一、整体系统架构完整说明

本平台采用四层架构设计，各层职责严格划分，数据单向流动。

**第一层：离线算法层。** 该层完全由现有代码库构成，包括config.py全局配置、run_pipeline.py总控调度器、chapter1_preprocessing.py至chapter4_evaluation.py四个处理模块。该层的输入是datasets/目录下的原始AIS数据（CSV/ZIP/Parquet），输出是files/outputs/目录下的全部中间产物与最终结果，具体包括outputs/preprocessing/下的train_df.parquet、val_df.parquet、test_df.parquet，outputs/clustering/下的聚类元数据JSON和SSPD矩阵文件，outputs/models/下的模型权重、scaler参数、训练日志、medoid前缀，outputs/evaluation/下的evaluation_summary.json和evaluation_results.json。该层由开发者通过命令行执行（python run_pipeline.py --mode full），平台不直接触发其运行。

**第二层：展示适配导出层。** 该层由platform/scripts/目录下的一组导出脚本构成，职责是将第一层的算法产物转化为面向前端消费的展示数据集。该层的核心产出物为visualization/目录下的四个文件：manifest.json（run元信息与产物路径索引）、windows.parquet（窗口级几何坐标与指标，地图页和筛选页的唯一数据源）、training_curves.parquet（汇总所有model_key的训练曲线数据）、cluster_catalog.parquet（汇总所有粗簇和细簇的元信息与指标）。该层还负责将当前outputs复制到outputs_archive/run_id/目录下实现run归档。数据流向为：读取第一层的outputs产物文件，调用chapter3和chapter4的推理与反投影函数生成窗口级坐标数据，输出到outputs_archive/run_id/visualization/目录。该层在每次完整pipeline运行后由开发者手动执行一次（python -m platform.scripts.export_all）。

**第三层：Streamlit应用层。** 该层由platform/目录下的全部平台代码构成，职责是读取第二层的展示数据集（以及第一层的部分原始产物用于诊断页面）并呈现为交互式Web界面。内部分为四个子层：core子层提供启动初始化、全局配置和类型定义；repos子层封装所有数据读取操作，对外提供参数化查询接口；services子层封装业务逻辑（指标计算、路由解释、在线推断等）；pages子层定义各个页面的UI布局和交互逻辑，components子层提供可复用的UI组件（KPI卡片、地图面板、训练曲线图等）。数据流向为：pages调用repos获取数据、调用services处理数据、调用components渲染结果。

**第四层：部署与运维层。** 该层包括本地开发环境配置（venv、requirements-platform.txt）、Docker容器化方案（Dockerfile、docker-compose.yml）、反向代理配置（Nginx WebSocket反代）。

层次间的数据流向总结：原始AIS数据经过第一层离线处理生成算法产物，算法产物经过第二层导出处理生成展示数据集，展示数据集被第三层Streamlit应用读取并渲染为交互界面，第四层提供运行环境支撑。

```mermaid
flowchart LR
  subgraph offline [OfflineLayer]
    datasets[datasets/]
    pipeline[run_pipeline.py]
    outputs[files/outputs/]
  end
  subgraph adapter [AdapterLayer]
    export[export_all_windows_parquet]
    archive[outputs_archive/]
  end
  subgraph ui [StreamlitLayer]
    app[files/platform/app.py]
  end
  datasets --> pipeline --> outputs
  outputs --> export --> archive
  archive --> app
```

（在 `files/platform/` 尚未实现时，上图表示**目标数据流**；离线层与 `outputs/` 以当前仓库为准。）

## 二、文件与目录完整组织结构

以files/目录为根，完整的目录树及每个文件的用途说明如下。

files/config.py：全局配置参数模块，定义Config数据类和CFG单例实例。所有算法超参数、路径常量、物理边界在此集中管理。平台通过from config import CFG引用，绝不修改其内容。

files/run_pipeline.py：主流程运行器，串联执行与文件头 **§49.1–§49.20** 一致的步骤清单（共 **20 个编号段**，含 **§49.12 步骤 11.5**）。平台不直接调用该文件，仅供开发者命令行使用。

files/chapter1_preprocessing.py：数据预处理模块，实现步骤1至9（数据读取、过滤、投影、切段、停泊检测、重采样、特征构造、数据集划分）。平台的export脚本可能import其中的特征构造函数。

files/chapter2_clustering.py：聚类模块，实现步骤10至15（粗聚类、SSPD计算、细聚类、medoid提取、样本质量分级）。平台的export脚本import其中的compute_sspd函数用于路由距离计算。

files/chapter3_model_training.py：模型训练模块，实现步骤16至17（逐簇归一化、Seq2Seq GRU训练）。平台的export脚本和inference_service import其中的TrajectorySeq2Seq类定义、denormalize_increments函数、normalize_features函数、select_hidden_units函数、predict_cv函数。

files/chapter4_evaluation.py：评估模块，实现步骤18至19（测试集评估、后处理验证）。平台的export脚本import其中的predict_single_window_gru函数、inverse_chain相关函数、_route_trajectory函数（需先抽为公共函数）、haversine_nm_vectorized函数。

files/outputs/：算法产物根目录，由pipeline自动生成。子目录包括preprocessing/、clustering/、models/、evaluation/、logs/。

files/outputs_archive/：归档目录，由第二层导出脚本生成。每个run归档为独立子目录，如outputs_archive/20260329_full_001/，内含完整的outputs副本加visualization/展示数据集。

files/platform/：Streamlit平台根目录，包含以下子结构。

files/platform/app.py：平台入口文件，调用core/bootstrap.py初始化运行环境（将files/加入sys.path、配置日志、读取settings），注册所有st.Page对象并调用st.navigation设置路由，渲染全局侧边栏的run选择器控件。

files/platform/.streamlit/config.toml：Streamlit服务器配置，设置主题颜色、布局宽模式、端口等。

files/platform/core/bootstrap.py：启动初始化模块，负责将files/根目录加入sys.path（使得import config成为可能），配置Python logging模块的格式和级别，初始化st.session_state的默认值字典。

files/platform/core/settings.py：平台自有配置模块，使用dataclass定义，字段包括OUTPUTS_ROOT（默认为files/outputs）、ARCHIVE_ROOT（默认为files/outputs_archive）、DEFAULT_RUN_ID（默认为latest或空字符串）、LOG_LEVEL（默认INFO）、MAP_CENTER_LAT、MAP_CENTER_LON、MAP_DEFAULT_ZOOM（默认值宜与 `CFG.GEO_LAT_*` / `GEO_LON_*` 研究区中心或规格书约定一致，例如 LA/LB 港区附近；勿写死与项目无关的坐标）。所有字段支持环境变量覆盖。

files/platform/core/types.py：类型定义模块，使用dataclass或TypedDict定义平台内部的数据结构，包括RunInfo（run_id、created_at、mode、paths等）、WindowRecord（对应windows.parquet的一行）、ClusterInfo（对应cluster_catalog.parquet的一行）、TrainingCurveRecord（对应training_curves.parquet的一行）、RouteResult（coarse_id、fine_id、model_key、route、各种距离字段）。

files/platform/core/constants.py：平台常量模块，定义颜色方案（HIST_COLOR为蓝色RGB列表、PRED_COLOR为橙色RGB列表、GT_COLOR为绿色RGB列表）、路由类型枚举（ROUTE_EXPERT、ROUTE_COARSE_GLOBAL、ROUTE_CV_FALLBACK，与 `windows.parquet` 中由 `model_key` 派生的语义一致）、页面标题映射等。

files/platform/repos/run_repo.py：Run仓库模块，提供list_available_runs函数（扫描ARCHIVE_ROOT下的子目录返回RunInfo列表）、load_manifest函数（读取指定run的manifest.json返回RunInfo）、resolve_path函数（将manifest中的相对路径解析为绝对路径）。使用st.cache_data缓存。

files/platform/repos/windows_repo.py：窗口仓库模块，提供query_windows函数（接收parquet_path、model_keys、route、ade_min、ade_max、coarse_id、limit等参数，使用Pandas读取并过滤windows.parquet返回DataFrame）、get_window_by_id函数（按traj_id和window_index精确查询单个窗口）、get_summary_stats函数（返回窗口总数、各route类型的窗口数、ADE/FDE均值等统计）。使用st.cache_data缓存，ttl设为30分钟。

files/platform/repos/model_repo.py：模型仓库模块，提供load_training_summary函数（读取training_summary.json）、load_training_curves函数（读取training_curves.parquet）、load_evaluation_summary函数（读取evaluation_summary.json）、load_evaluation_results函数（读取evaluation_results.json）、load_cluster_catalog函数（读取cluster_catalog.parquet）。使用st.cache_data缓存。

files/platform/repos/diagnostics_repo.py：诊断仓库模块，提供scan_outputs函数（遍历outputs目录检查所有预期文件是否存在）、check_file_integrity函数（验证Parquet文件可读、JSON文件可解析、npy文件可加载）、generate_diagnostics_report函数（汇总所有检查结果返回诊断报告字典）。

files/platform/services/metrics_service.py：指标服务模块，提供compute_baseline_comparison函数（从evaluation_summary.json提取CV、Global GRU、Expert GRU三组ADE/FDE并计算相对改进百分比）、compute_per_cluster_ranking函数（从evaluation_results.json提取per-cluster ADE并排序）、compute_error_distribution函数（从windows.parquet计算ADE/FDE的分位数和直方图数据）。

files/platform/services/routing_service.py：路由解释服务模块，提供 explain_route（给定窗口的路由信息生成可读说明，**示例**：粗簇编号、SSPD 米数、`model_cluster_{model_key}_best.pt` 等均以**当前 run 的** `coarse_cluster_meta` / `model_key` 为准，勿写死为某一组 C0–C7）、load_medoid_coords（读取 medoid npy 并反投影为 WGS84 叠加地图）。

files/platform/services/inference_service.py：在线推断服务模块（可选页面的后端），提供load_model_cached函数（使用st.cache_resource加载PyTorch模型）、predict_window函数（给定历史窗口特征和最后UTM坐标，执行完整的路由、推理、反归一化、坐标反投影链路）。该模块import chapter3和chapter4的函数完成实际计算。

files/platform/services/export_service.py：导出服务模块，提供export_windows_parquet函数（生成windows.parquet的主逻辑）、export_training_curves函数（汇总所有training_log JSON为单个Parquet）、export_cluster_catalog函数（汇总聚类元数据JSON为单个Parquet）、build_manifest函数（生成manifest.json）。

files/platform/services/archive_service.py：归档服务模块，提供archive_current_run函数（将当前outputs复制到outputs_archive/run_id/目录、调用export_service生成visualization产物、写入manifest.json）。

files/platform/services/diagnostics_service.py：诊断服务模块，调用diagnostics_repo的检查函数并生成格式化的诊断报告，包括缺失文件列表、损坏文件列表、指标一致性检查结果（如windows.parquet聚合ADE是否与evaluation_summary.json一致）。

files/platform/components/sidebar.py：侧边栏组件，渲染run选择器（selectbox列出所有可用run）、全局筛选器（model_key多选、route类型多选、ADE区间滑块），将选中值写入st.session_state。

files/platform/components/kpi_cards.py：KPI卡片组件，接收指标字典渲染一行st.metric卡片（Expert ADE、Expert FDE、改进百分比），可选内嵌迷你趋势图。

files/platform/components/map_panel.py：地图面板组件，接收窗口DataFrame和选中窗口索引，构建pydeck Deck对象（包含历史PathLayer、预测PathLayer、真值PathLayer），设置tooltip显示traj_id、model_key、ADE，返回pydeck_chart事件用于联动。

files/platform/components/cluster_panel.py：聚类面板组件，接收cluster_catalog DataFrame和选中的coarse_id，渲染聚类分布柱状图、medoid前缀地图叠加层、簇信息卡片。

files/platform/components/training_panel.py：训练面板组件，接收训练曲线DataFrame和选中的model_key列表，渲染Plotly多线折线图（x轴epoch、y轴val_ade_tf0）、最佳epoch标注点。

files/platform/components/tables.py：表格组件，提供通用的可排序可搜索DataFrame展示函数，包裹st.dataframe并添加导出CSV按钮。

files/platform/pages/01_总览.py：总览页面。

files/platform/pages/02_轨迹地图.py：轨迹地图页面。

files/platform/pages/03_簇与路由.py：簇与路由分析页面。

files/platform/pages/04_训练监控.py：训练监控页面。

files/platform/pages/05_评估报告.py：评估报告页面。

files/platform/pages/06_产物诊断.py：产物诊断页面。

files/platform/pages/07_导出与归档.py：导出与归档页面（可选）。

files/platform/pages/08_在线推断.py：在线推断页面（可选）。

files/platform/scripts/export_all.py：一键导出脚本，按顺序调用export_service的各函数生成完整的visualization目录。

files/platform/scripts/export_windows_dataset.py：独立的windows.parquet生成脚本，可单独运行。

files/platform/scripts/build_training_curves_table.py：独立的training_curves.parquet生成脚本。

files/platform/scripts/build_cluster_catalog.py：独立的cluster_catalog.parquet生成脚本。

files/platform/scripts/archive_current_outputs.py：归档脚本，将当前outputs复制到outputs_archive并生成visualization产物。

files/platform/scripts/validate_run_outputs.py：产物验证脚本，检查指定run的所有文件完整性。

files/platform/requirements-platform.txt：平台依赖清单。

files/platform/tests/：测试目录（可选）。

## 三、每个功能模块的详细设计

### 3.1 总览页面（01_总览.py）

**输入数据：** 当前选中 run 的 `evaluation_summary.json`（通过 model_repo.load_evaluation_summary 获取）、`windows.parquet` 的统计概要（通过 windows_repo.get_summary_stats 获取）。可选输入：预处理健全性指标（从 `evaluation_results.json` 顶层键 **`preprocessing_sanity`** 读取；**以该文件实际顶层键为准**，勿使用不存在的 `preprocessing_sanity_checks`）。

**内部处理逻辑：** 页面加载时，首先从 sidebar 获取当前选中的 run_id。然后调用 model_repo.load_evaluation_summary 获取评估摘要（总体 ADE/FDE）；其中 **`expert_gru` 在摘要中多为 `ade`、`fde`、`n_per_cluster_keys` 等**，**逐簇 ADE 在 `evaluation_results.json` 的 `expert_gru.per_cluster_ade`**。调用 metrics_service.compute_baseline_comparison 计算 Expert 相对 CV 的改进百分比，公式为 $\text{improvement} = \frac{\text{ADE}_\text{CV} - \text{ADE}_\text{Expert}}{\text{ADE}_\text{CV}} \times 100\%$。调用 windows_repo.get_summary_stats 获取窗口总数、各 **route** 类型（由 `model_key` 派生的 expert / coarse_global / cv_fallback）分布、ADE/FDE 的均值和中位数。可选地，从 `evaluation_results.json` 的 `preprocessing_sanity` 构建预处理漏斗或指标卡片（完整漏斗若需多阶段行数，可结合预处理元数据或另行汇总）。

**输出渲染：** 顶部使用kpi_cards组件展示四个核心指标卡片——Expert ADE（海里）、Expert FDE（海里）、相对CV改进百分比、测试窗口总数。卡片使用st.columns水平排列。中部左侧使用Plotly柱状图展示三组模型（CV Baseline、Global GRU、Expert GRU）的ADE/FDE对比，x轴为模型名称、y轴为海里值、使用grouped bar模式同时展示ADE和FDE。中部右侧使用Plotly饼图或环形图展示路由类型分布（expert、coarse_global、cv_fallback各占比多少）。下部可选展示预处理漏斗图——使用Plotly漏斗图组件依次展示原始数据行数、船型过滤后、地理过滤后、停泊剔除后、重采样后、最终训练集行数，每个阶段标注留存率百分比。

**与其他模块的接口约定：** sidebar组件在session_state中设置current_run_root（Path类型）；model_repo函数接收JSON文件路径返回Python字典；windows_repo函数接收Parquet路径和过滤参数返回Pandas DataFrame；metrics_service函数接收摘要字典返回指标字典。

### 3.2 轨迹地图页面（02_轨迹地图.py）

**输入数据：** 当前选中run的windows.parquet（通过windows_repo.query_windows获取经过筛选的子集DataFrame）。侧边栏提供的筛选条件包括：model_key多选、route类型多选、ADE区间滑块、coarse_id选择、traj_id搜索框。

**内部处理逻辑：** 页面加载时从session_state获取筛选条件，调用windows_repo.query_windows传入所有筛选参数和limit=200（限制最多返回200个窗口以保证渲染性能）。若返回DataFrame为空，显示st.warning并st.stop()。对返回的DataFrame，提取选中窗口（默认为第一行，可通过左侧面板的表格点击或selectbox切换）。对选中窗口，解析hist_coords、pred_coords、gt_coords三个坐标列表字段。构建三个pydeck PathLayer：历史路径层（蓝色RGB为70,130,255，线宽5像素）、预测路径层（橙色RGB为255,140,0，线宽5像素）、真值路径层（绿色RGB为0,180,120，线宽5像素）。每个PathLayer设置pickable=True和id属性以支持选择事件。ViewState以选中窗口的第一个历史坐标点为中心，zoom为11。可选地，叠加medoid前缀层——调用routing_service.load_medoid_coords获取选中窗口所属粗簇的medoid前缀WGS84坐标，以灰色虚线PathLayer渲染。

**输出渲染：** 页面分为左右两栏。左栏占三分之一宽度，上部为筛选控件区（model_key多选框、route类型多选框、ADE范围滑块、traj_id搜索输入框），下部为窗口列表表格（展示traj_id、window_index、model_key、route、ade_window_nm列，点击行可切换选中窗口）。右栏占三分之二宽度，为pydeck地图渲染区域。右栏下方为选中窗口的详情卡片，使用st.columns展示traj_id、MMSI、时间范围、model_key、route类型、ADE值、FDE值、coarse_id、fine_id。可选地，展示逐步误差折线图——使用Plotly折线图以步骤索引为x轴、error_seq_nm各元素为y轴，直观展示预测误差随预测步长的增长趋势。

**性能优化措施：** limit参数限制查询结果数量为200行以内。地图仅渲染选中的单个窗口的三条路径（而非所有200个窗口的路径同时叠加）。窗口列表表格使用st.dataframe的分页功能（height参数限制可见行数）。对于ADE特别大或特别小的极端窗口，可选添加Douglas-Peucker简化以减少PathLayer数据点（但由于L_IN和L_OUT仅为10步即20个点，此优化在当前参数下不必要）。

### 3.3 簇与路由分析页面（03_簇与路由.py）

**输入数据：** cluster_catalog.parquet（通过model_repo.load_cluster_catalog获取）、各粗簇的coarse_cluster_meta.json和fine_cluster_meta.json（通过直接读取outputs/clustering/目录下的文件获取）、medoid前缀npy文件（通过routing_service.load_medoid_coords获取）、windows.parquet的路由分布统计。

**内部处理逻辑：** 加载cluster_catalog获取所有粗簇和细簇的元信息，包括簇ID、轨迹数量、噪声比例、样本质量分布。加载coarse_cluster_meta.json获取每个粗簇的HDBSCAN参数和轮廓系数等诊断信息。从windows.parquet统计每个model_key被路由到的窗口数和平均ADE。对用户选中的粗簇，加载该簇的medoid前缀坐标（medoid_prefix_C*.npy），调用pyproj反投影为WGS84坐标。对细簇展示，加载fine_cluster_meta.json获取DBSCAN参数、噪声阈值、细簇数量。

**输出渲染：** 页面顶部展示粗聚类概况表格——列为粗簇 ID（以 `coarse_cluster_meta.json` 为准，**数量非固定**）、轨迹数量、细簇数量、噪声比例、模型类型（细簇专家 `Cx_Fy` vs 粗簇通用 `Cx_global`）。表格行可点击选中粗簇。中部左侧为粗簇级地图面板——使用 pydeck ScatterplotLayer 在地图上为每个粗簇的 medoid 起点标注不同颜色的点，PathLayer 展示 medoid 前缀路径。颜色使用 tab20 调色板映射粗簇 ID。中部右侧为选中粗簇的细簇分解表格——列为细簇 ID、轨迹数量、样本质量分布（高/中/低比例）、对应 `model_key`、平均 ADE。下部为路由解释面板——当用户在地图页面选中某个窗口并通过 session_state 传递到此页面时，调用 routing_service.explain_route 生成该窗口的路由解释文本。可选展示 PCA 三维散点图——使用 Plotly 3D scatter 展示训练集轨迹在 PCA 降维后的主成分空间分布，颜色按粗簇 ID 着色。

### 3.4 训练监控页面（04_训练监控.py）

**输入数据：** training_curves.parquet（通过model_repo.load_training_curves获取）、training_summary.json（通过model_repo.load_training_summary获取）。

**内部处理逻辑：** 加载training_curves.parquet获取所有model_key的逐epoch训练数据，包含epoch、train_loss、val_loss（如有）、val_ade_tf0、val_ade_tf1（如有）、tf_ratio等列。加载training_summary.json获取每个model_key的最终指标、best epoch、隐藏单元数、batch size等元信息。用户通过multiselect选择要对比的model_key列表（默认选中前5个按ADE排序的最优模型）。对选中的model_key过滤training_curves DataFrame。

**输出渲染：** 顶部为模型摘要表格——展示所有 `model_key` 的 final_val_ade、best_epoch、hidden_units、dropout、batch_size 等字段，支持按 ADE 升序排序。中部为核心训练曲线图——使用 Plotly 多线折线图，x 轴为 epoch（`0` 至 `NUM_EPOCHS-1`，默认 `NUM_EPOCHS=55` 时为 0–54），y 轴为 `val_ade_tf0`，每个 `model_key` 一条线。图表设置 `hovermode="x unified"`。可选添加 best epoch 标注点。下部为 Teacher Forcing 与损失——**须与 `chapter3_model_training.train_single_model` 中 TF 调度一致**（见 `CFG.TF_HOLD_EPOCHS`、`TF_ZERO_FROM_EPOCH`、`TF_DECAY_PER_EPOCH`）：前 `TF_HOLD_EPOCHS` 个 epoch 内 `tf_ratio = max(0.5, TF_INIT - epoch * 0.5 / TF_HOLD_EPOCHS)`；`epoch >= TF_ZERO_FROM_EPOCH` 时 `tf_ratio = 0`；中间段由 0.5 起按每 epoch `TF_DECAY_PER_EPOCH` 衰减。**以 `training_log_*.json` 中记录的 `tf_ratio` 序列为准绘制**，勿使用「前 10 epoch 恒为 1.0、再按 0.02 线性降到 50」等与代码不符的虚构曲线。最下部可选展示 Scaler 参数表格——对选中的 `model_key` 读取对应 scaler JSON。

### 3.5 评估报告页面（05_评估报告.py）

**输入数据：** evaluation_summary.json、evaluation_results.json、windows.parquet的ADE/FDE分布数据。

**内部处理逻辑：** 加载 `evaluation_summary.json` 获取总体指标（各基线 ADE/FDE）。加载 `evaluation_results.json` 获取 **per-cluster ADE**（如 `expert_gru.per_cluster_ade`）、健全性检查结果（顶层键以代码为准：**`preprocessing_sanity`、`clustering_sanity`、`training_sanity`**，勿写成 `*_checks`）、后处理聚类验证结果。从 `windows.parquet` 计算 ADE/FDE 的描述性统计与直方图数据。调用 metrics_service.compute_per_cluster_ranking 按 ADE 升序排列所有 `model_key`。

**输出渲染：** 顶部为总体对比面板——使用kpi_cards展示Expert ADE/FDE、CV Baseline ADE/FDE、改进百分比。中部左侧为ADE分布直方图——使用Plotly histogram展示所有测试窗口的ADE分布，标注均值和中位数竖线。中部右侧为FDE分布直方图——同ADE。下部为per-cluster ADE排名表——使用Plotly水平柱状图按ADE降序排列所有model_key，颜色从绿到红映射ADE值大小。可选展示per-cluster雷达图——使用go.Scatterpolar对比不同粗簇在ADE、FDE、窗口数量、路由覆盖率等多维度上的表现。最下部为健全性检查报告——使用st.expander可折叠面板，分别展示预处理健全性（插值率、停泊剔除率、碰撞率等是否通过阈值）、聚类健全性（噪声比例、簇数是否在预期范围）、训练健全性（所有模型是否训练完成、有无跳过的模型）。

### 3.6 产物诊断页面（06_产物诊断.py）

**输入数据：** 当前选中run的完整outputs目录结构。

**内部处理逻辑：** 调用diagnostics_repo.scan_outputs遍历outputs目录，检查以下预期文件是否存在：preprocessing/目录下的train_df.parquet、val_df.parquet、test_df.parquet；clustering/目录下的coarse_cluster_meta.json、fine_cluster_meta.json、coarse_assignment_meta.json及所有SSPD矩阵文件；models/目录下的每个model_key对应的model_cluster_*_best.pt、scaler_*.json、training_log_*.json、medoid前缀npy文件；evaluation/目录下的evaluation_summary.json和evaluation_results.json。对每个存在的文件调用check_file_integrity进行完整性校验（Parquet可读、JSON可解析、npy可加载、pt文件可反序列化）。比较windows.parquet中的聚合ADE与evaluation_summary.json中的ADE是否一致（允许浮点误差1e-4海里）。

**输出渲染：** 顶部为诊断状态总览——使用红绿灯图标（st.success/st.warning/st.error）汇总展示文件完整性状态（全部通过、部分缺失、严重缺失）。中部为文件清单表格——列为文件路径、状态（存在/缺失/损坏）、文件大小、最后修改时间。损坏或缺失的文件行高亮显示为红色背景。下部为一致性检查结果——展示windows.parquet聚合ADE与evaluation_summary.json ADE的差值，如超出阈值则标红警告。

## 四、所有技术选型的最终决策

**UI框架：** Streamlit（建议 **≥1.36** 以使用 `st.navigation` / `st.Page`；具体上界在 `requirements-platform.txt` 中锁定并经冒烟测试确认）。选型理由：与现有 Python 生态同构，原生支持地图、图表、缓存、多页路由。

**多页路由：** st.navigation加st.Page（Streamlit v1.36加引入的新API）。选型理由：官方推荐的标准化多页方案，消除旧方案的UI闪烁和session_state意外重置问题。

**地图渲染：** pydeck大于等于0.9小于1.0（通过st.pydeck_chart调用）。选型理由：WebGL GPU加速渲染，PathLayer直接消费坐标数组并支持per-path颜色，Streamlit原生集成无需额外安装，支持selection事件用于交互联动。

**图表库：** Plotly大于等于6小于7（通过st.plotly_chart调用）。选型理由：交互能力强（悬浮提示、框选放大、图例切换），支持多线折线图、柱状图、饼图、雷达图、热力图、漏斗图、3D散点图等本项目所需的全部图表类型。

**数据存储格式：** Apache Parquet（通过pyarrow大于等于15小于22读写）。选型理由：列式存储支持列裁剪和高效压缩，嵌套类型（list列）支持坐标序列存储，与Pandas无缝集成。

**数据处理库：** Pandas大于等于2.2小于2.3加NumPy大于等于2.0小于3.0。选型理由：项目现有代码的基础依赖，API成熟稳定。

**坐标投影：** pyproj大于等于3.7小于3.8。选型理由：项目现有代码已使用，UTM Zone 11N（EPSG:32611）到WGS84（EPSG:4326）反投影的唯一可靠库，Transformer对象支持向量化批量转换。

**深度学习运行时：** PyTorch（版本与训练环境一致，建议torch大于等于2.2）。选型理由：直接加载现有checkpoint，所有推理链路无需修改。不做ONNX转换。

**容器化：** Docker，使用多阶段构建。基础镜像python:3.11-slim。选型理由：标准化部署环境，解决pyproj等C库依赖问题。

**反向代理（可选）：** Nginx。选型理由：WebSocket反代支持Streamlit交互特性，Basic Auth支持简单访问控制。

## 五、关键实现逻辑的详细描述

### 5.1 平台启动初始化逻辑（bootstrap.py加app.py）

bootstrap.py在被import时执行以下操作。第一步，获取当前文件（bootstrap.py）的绝对路径，向上两级找到files/根目录（即platform/的父目录），将该路径加入sys.path的首位，使得import config和import chapter3_model_training等成为可能。第二步，配置Python logging：创建名为"platform"的根日志器，设置级别为settings.LOG_LEVEL，添加StreamHandler到stdout，格式为"%(asctime)s %(name)s %(levelname)s %(message)s"。第三步，定义init_session_state函数，该函数接收Streamlit的session_state对象，为以下键设置默认值（仅当键不存在时设置）：current_run_id设为空字符串、current_run_root设为None、selected_model_keys设为空列表、selected_route设为None、ade_range设为(0.0, 10.0)元组、selected_window_index设为0。

app.py作为Streamlit入口文件执行以下操作。第一步，调用st.set_page_config设置page_title为"AIS轨迹预测可视化平台"、layout为"wide"、initial_sidebar_state为"expanded"。第二步，import bootstrap模块（触发sys.path注入和logging配置），调用bootstrap.init_session_state(st.session_state)。第三步，注册所有页面对象：overview_page = st.Page("platform/pages/01_总览.py", title="总览", default=True)，以此类推注册所有页面。第四步，使用字典组织页面分组：pages字典的键为分组标题（如"核心分析"包含总览、轨迹地图、簇与路由，"模型与评估"包含训练监控、评估报告，"系统管理"包含产物诊断和可选页面）。第五步，调用pg = st.navigation(pages, position="sidebar")和pg.run()。第六步，在pg.run()之前渲染侧边栏的run选择器：调用run_repo.list_available_runs获取可用run列表，通过st.sidebar.selectbox让用户选择run_id，将选中run的根路径写入session_state["current_run_root"]。

### 5.2 windows.parquet导出逻辑（export_windows_dataset.py）

该脚本是整个第二层的核心，其逻辑如下。

第一步，加载必要的产物文件：读取 test_df.parquet 获得测试集 DataFrame；读取 coarse_cluster_meta.json、fine_cluster_meta.json、coarse_assignment_meta.json 获得聚类元数据；读取所有 scaler JSON 构建字典（键为 `model_key`，如 `Cx_Fy`、`Cx_global` 等，**x/y 以实际聚类结果为准**）；读取所有 medoid npy；初始化 pyproj Transformer（EPSG:32611 → EPSG:4326，always_xy=True）。

第二步，定义公共路由函数。从 `chapter4_evaluation` 导入 `_route_trajectory`（宜重构为模块级公共函数并扩展返回值）。**当前实现**仅返回 `(model_key, scaler_key)`；导出脚本应在此基础上**补全或派生**：`coarse_id`/`fine_id`（若能从 `model_key` 解析）、**`route`**（展示用枚举：由 `model_key` 判定——匹配 `cv_fallback` 为 CV 回退；匹配 `*_global` 为粗簇通用；匹配 `C*_*` 且非 global 为细簇专家）、以及 `coarse_dist_m`、`fine_dist_m`、`noise_threshold_m` 等（若保留现有函数签名，则需在包装层用额外 SSPD 调用写入）。

第三步，遍历测试集的每条轨迹。对每条轨迹（按traj_id分组），排序后检查长度是否大于等于L_IN加L_OUT（20步）。若不足则跳过。构造5维归一化特征序列（delta_x_m_norm、delta_y_m_norm、SOG_ms_norm、sin_COG_norm、cos_COG_norm）。

第四步，滑动窗口遍历。对每条轨迹，从索引0开始以stride=1滑动窗口，每个窗口覆盖L_IN步历史加L_OUT步未来。对每个窗口：提取UTM坐标前缀（窗口前L_IN步的x_m和y_m列），调用路由函数确定model_key和route诊断信息；加载对应scaler和模型checkpoint；调用predict_single_window_gru执行推理生成预测的UTM增量序列；调用inverse_chain中的反归一化和坐标反投影逻辑，将预测UTM坐标和真值UTM坐标转为WGS84经纬度；调用haversine_nm_vectorized计算逐步误差序列、ADE和FDE。

第五步，构建窗口记录。对每个窗口构建一个字典，包含：run_id、split（固定为test）、traj_id、mmsi（从DataFrame提取）、window_index、hist_start_ts和hist_end_ts和pred_end_ts（从BaseDateTime列提取）、coarse_id、fine_id、model_key、scaler_key、route、coarse_dist_m、fine_dist_m、ade_window_nm、fde_window_nm、error_seq_nm（长度L_OUT的浮点数列表）、hist_coords（长度L_IN的经纬度对列表，格式为lon在前lat在后以匹配pydeck要求）、pred_coords（长度L_OUT的经纬度对列表）、gt_coords（长度L_OUT的经纬度对列表）。

第六步，异常过滤。在写入Parquet之前，过滤掉以下异常窗口：ade_window_nm或fde_window_nm为NaN或Inf的窗口（标记为diverged并写入单独的异常日志）；pred_coords中包含超出地理边界值的窗口。

第七步，写入Parquet。将所有窗口记录组装为Pandas DataFrame，使用pd.DataFrame(rows).to_parquet(out_path, index=False)写入。pyarrow自动将Python列表列转为Parquet的list类型。

第八步，生成manifest.json。写入run_id、created_at时间戳、mode、n_windows（有效窗口数）、n_diverged（发散窗口数）、paths（各文件相对路径）。

### 5.3 模型加载与在线推理逻辑（inference_service.py）

load_model_cached函数使用st.cache_resource装饰器，接收checkpoint_path字符串和model_key字符串作为参数。内部逻辑为：根据model_key确定隐藏单元数（调用select_hidden_units或从training_summary.json读取）；实例化TrajectorySeq2Seq模型（传入INPUT_DIM=5、OUTPUT_DIM=2、hidden_units、num_layers=2、dropout=0.2）；调用torch.load(checkpoint_path, map_location=torch.device("cpu"), weights_only=True)加载权重；调用model.load_state_dict(state_dict)和model.eval()；返回模型对象。

predict_window函数接收历史窗口的5维特征数组（形状为L_IN乘5）和最后一个观测点的UTM坐标（x_m和y_m）、model_key、scaler字典。内部逻辑为：构造输入张量并unsqueeze batch维度；在torch.no_grad()上下文中调用model forward生成预测增量序列；调用denormalize_increments使用scaler反归一化预测增量；在UTM坐标系中累加增量得到预测UTM序列；调用pyproj Transformer将预测UTM序列反投影为WGS84经纬度序列；返回预测经纬度序列和反归一化后的UTM坐标序列。

### 5.4 缓存与状态管理策略

st.cache_data的使用场景和参数设定如下。所有JSON文件读取函数（load_evaluation_summary、load_training_summary等）使用st.cache_data，不设ttl（文件在单次展示中不会变化）。windows.parquet的query_windows函数使用st.cache_data(ttl="30m")，因为用户可能在同一会话中切换不同的过滤条件，缓存可避免重复读取文件，但30分钟后失效释放内存。training_curves.parquet的读取使用st.cache_data。所有cache_data函数的参数列表必须全部是可哈希的（字符串、数字、元组），不能传入列表或字典——将列表参数转为元组。

st.cache_resource的使用场景如下。PyTorch模型加载（load_model_cached），每个checkpoint路径对应一个缓存实例，跨所有会话共享。pyproj.Transformer实例，全局唯一，在bootstrap阶段创建并缓存。

st.session_state的使用规范如下。所有键名使用蛇形命名法且添加统一前缀避免冲突：current_run_id、current_run_root、selected_model_keys、selected_route、ade_range、selected_window_index、selected_coarse_id。页面间联动通过session_state实现——例如在地图页面选中某个窗口并记录其coarse_id到session_state，切换到簇与路由页面时自动高亮该coarse_id。init_session_state函数使用setdefault语义确保已有值不被覆盖。

### 5.5 地图渲染的核心逻辑

所有地图渲染均通过map_panel.py组件封装。该组件接收一个窗口记录（字典或Series），提取hist_coords、pred_coords、gt_coords三个坐标列表。每个坐标列表的格式为嵌套列表，外层长度为L_IN或L_OUT，内层为二元列表（第一个元素为longitude、第二个为latitude），这与pydeck PathLayer要求的坐标顺序一致。

构建三个PathLayer时的关键参数设定：data参数接收包含单条记录的列表（即[record_dict]），get_path参数为字段名字符串（如"hist_coords"），get_color参数为常量RGB列表，get_width参数为常量整数，pickable设为True，id设为唯一字符串（如"hist_path"）。tooltip配置为显示traj_id、model_key和ADE值的模板字符串。ViewState以历史路径第一个点的经纬度为中心（注意pydeck ViewState的latitude和longitude参数对应地理纬度和经度，与坐标列表中lon-lat的顺序相反）。

对于多窗口对比展示（如同时展示同一轨迹的多个窗口或不同模型的预测结果），使用不同透明度区分当前选中窗口（不透明）和其他窗口（半透明）。每页pydeck图表数量控制在8个以内以避免WebGL上下文耗尽。

## 六、数据接口完整规范

### 6.1 现有产物的直接读取接口

evaluation_summary.json的读取接口：函数签名为 load_evaluation_summary(json_path: str) -> dict。典型结构包含 `cv_baseline`、`global_gru_baseline`（可选）、`expert_gru`、`nn_history_baseline`（可选）等子字典（各含 `ade`、`fde` 等）。**摘要中的 `expert_gru` 通常不含逐簇字典**；**逐簇 ADE 在 `evaluation_results.json` → `expert_gru.per_cluster_ade`**。平台开发须同时区分两文件职责，避免从摘要误读 per-cluster 表。

training_log JSON的读取接口：函数签名为load_training_log(json_path: str) -> pd.DataFrame，返回DataFrame的列包括epoch（int）、train_loss（float）、val_ade_tf0（float）、val_ade_tf1（float，可能缺失）、tf_ratio（float）。

聚类元数据的读取接口：函数签名为load_cluster_meta(cluster_dir: Path) -> tuple，返回三元组（coarse_meta字典、fine_meta字典、assign_meta字典）。

### 6.2 新增展示数据集的Schema规范

**evaluation_results.json 顶层键**：以 `chapter4_evaluation.py` 写入为准（含 `preprocessing_sanity`、`clustering_sanity`、`training_sanity` 等）；勿使用不存在的 `*_checks` 后缀键名。

windows.parquet 的完整 Schema：run_id 为 string；split 固定为 test；traj_id、mmsi、window_index；时间戳列；coarse_id、fine_id（可空）；**model_key**、**scaler_key** 与管线一致；**route** 为 **展示用派生字段**，取值 `expert` | `coarse_global` | `cv_fallback` | `diverged`，由 **model_key**（及是否发散）映射，**并非** `_route_trajectory` 直接返回的字符串；coarse_dist_m、fine_dist_m（可空）；ade_window_nm、fde_window_nm；error_seq_nm（长度 L_OUT）；hist_coords / pred_coords / gt_coords 为嵌套 list，内层为 [lon, lat]。

training_curves.parquet的Schema：model_key为string类型；epoch为int32类型；train_loss为float64类型；val_ade_tf0为float64类型；tf_ratio为float64类型。

cluster_catalog.parquet的Schema：coarse_id为int16类型；fine_id为int16类型可空（粗簇行为null）；level为string类型取值coarse或fine；n_trajs为int32类型；noise_ratio为float32类型；quality_high_ratio为float32类型；quality_med_ratio为float32类型；model_key为string类型；mean_ade_nm为float64类型可空。

manifest.json的完整字段：run_id为字符串；created_at为ISO8601时间戳字符串；mode为字符串取值trial或full；n_model_keys为整数；n_windows为整数；n_diverged为整数；paths为字典含evaluation_summary、evaluation_results、windows_parquet、training_curves_parquet、cluster_catalog_parquet五个键，值为相对路径字符串。

## 七、部署方案

### 7.1 本地开发环境配置

第一步，确保Python版本为3.10或3.11（与训练环境一致）。第二步，进入files目录创建虚拟环境：执行python -m venv .venv，然后激活虚拟环境（Linux/Mac执行source .venv/bin/activate，Windows执行.venv\Scripts\activate）。第三步，安装依赖：执行pip install -r platform/requirements-platform.txt。第四步，确认pipeline已运行完毕（outputs目录下有完整产物）。第五步，运行展示数据导出：执行python -m platform.scripts.export_all（该命令将生成outputs_archive/latest/visualization/目录）。第六步，启动平台：执行streamlit run platform/app.py。浏览器自动打开http://localhost:8501。

### 7.2 依赖管理

`requirements-platform.txt` **建议内容（示例下界，实现前须锁定并跑通）**：streamlit（≥1.36，按页面所需 API 测至稳定版本）、pandas、numpy、pyarrow（建议 ≥15 以利嵌套 list）、plotly、pydeck、pyproj、**torch（必须与训练环境 `pip freeze` 一致）**。

注意事项：`torch` 若部署为 CPU-only 可减小体积（`--index-url https://download.pytorch.org/whl/cpu`）。**勿在本文中写死未经安装的次版本号**；以生成 `requirements-platform.txt` 时的可复现环境为准。

### 7.3 Docker部署

Dockerfile采用多阶段构建模式。Builder阶段使用python:3.11-slim基础镜像，安装系统级编译依赖（apt-get install -y libproj-dev build-essential），创建虚拟环境，安装CPU-only PyTorch和全部Python依赖。Runtime阶段使用python:3.11-slim基础镜像，仅安装运行时系统库（apt-get install -y libproj25 proj-data curl），从builder阶段复制虚拟环境，复制项目代码。设置环境变量PYTHONDONTWRITEBYTECODE=1、PYTHONUNBUFFERED=1、STREAMLIT_SERVER_HEADLESS=true、STREAMLIT_SERVER_PORT=8501、PYTHONPATH=/app/files、OMP_NUM_THREADS=1、OPENBLAS_NUM_THREADS=1。暴露端口8501。添加HEALTHCHECK指令：CMD curl --fail http://localhost:8501/_stcore/health。ENTRYPOINT为streamlit run /app/files/platform/app.py --server.address=0.0.0.0 --server.port=8501。

docker-compose.yml定义单个服务ais_dashboard，build当前目录，端口映射8501到8501，volumes挂载./files/outputs到/app/files/outputs和./files/outputs_archive到/app/files/outputs_archive，environment设置PYTHONPATH=/app/files和OMP_NUM_THREADS=1。

### 7.4 运行命令汇总

本地开发启动：cd files && streamlit run platform/app.py。导出展示数据：cd files && python -m platform.scripts.export_all。归档当前run：cd files && python -m platform.scripts.archive_current_outputs --run-id 20260329_full_001。验证产物完整性：cd files && python -m platform.scripts.validate_run_outputs --run-root outputs。Docker构建：docker build -t ais-dashboard .。Docker运行：docker run -p 8501:8501 -v $(pwd)/files/outputs:/app/files/outputs -v $(pwd)/files/outputs_archive:/app/files/outputs_archive ais-dashboard。

## 八、分阶段开发路线图

### Phase 0：展示数据层补齐（预计3至4天）

交付物：export_windows_dataset.py脚本、build_training_curves_table.py脚本、build_cluster_catalog.py脚本、archive_current_outputs.py脚本、export_all.py一键导出脚本、manifest.json生成逻辑。

验收标准一：对一次完整full模式pipeline运行的outputs目录，执行export_all脚本后在outputs_archive/run_id/visualization/目录下生成manifest.json、windows.parquet、training_curves.parquet、cluster_catalog.parquet四个文件。验收标准二：windows.parquet中随机抽样100个窗口计算聚合ADE，与evaluation_summary.json中的Expert ADE差异小于0.01海里。验收标准三：training_curves.parquet包含所有model_key的完整训练曲线数据，行数等于model_key数量乘以NUM_EPOCHS。验收标准四：manifest.json中n_windows等于windows.parquet的行数。

前置修复项：将 `chapter4_evaluation.py` 中的 `_route_trajectory` 重构为可复用公共函数并返回诊断字段（coarse_id、fine_id、距离、与展示用 route 派生规则一致）；**无需**因 `D_H_TINY` 修改 `config.py`（字段已存在）。

### Phase 1：平台骨架与核心展示页面（预计4至5天）

交付物：app.py入口文件、core/目录（bootstrap.py、settings.py、types.py、constants.py）、repos/目录（run_repo.py、model_repo.py）、components/目录（sidebar.py、kpi_cards.py）、pages/01_总览.py、pages/04_训练监控.py、pages/05_评估报告.py、requirements-platform.txt、.streamlit/config.toml。

验收标准一：streamlit run platform/app.py能正常启动，侧边栏显示可用run列表。验收标准二：总览页面展示Expert/CV的ADE/FDE对比柱状图和KPI卡片，数值与evaluation_summary.json一致。验收标准三：训练监控页面可选择多个model_key叠加展示训练曲线折线图。验收标准四：评估报告页面展示per-cluster ADE排名和健全性检查结果。验收标准五：以上三个页面在不加载任何PyTorch模型的情况下即可完成全部渲染（仅读取JSON和Parquet文件）。

### Phase 2：轨迹地图与簇路由分析（预计5至6天）

交付物：repos/windows_repo.py、services/routing_service.py、services/metrics_service.py、components/map_panel.py、components/cluster_panel.py、pages/02_轨迹地图.py、pages/03_簇与路由.py。

验收标准一：轨迹地图页面可按model_key、route、ADE区间筛选窗口，选中窗口后在pydeck地图上展示历史（蓝色）、预测（橙色）、真值（绿色）三条路径。验收标准二：可切换选中窗口，地图和详情卡片联动更新。验收标准三：簇与路由页面展示粗簇概况表格和medoid前缀地图，选中粗簇后展示细簇分解信息。验收标准四：从地图页面选中窗口后切换到簇与路由页面，能自动高亮该窗口所属的粗簇和细簇。

### Phase 3：诊断页面与系统健壮性（预计2至3天）

交付物：repos/diagnostics_repo.py、services/diagnostics_service.py、pages/06_产物诊断.py、scripts/validate_run_outputs.py。

验收标准一：产物诊断页面能扫描outputs目录并以表格形式展示所有预期文件的存在状态。验收标准二：对人为删除某个文件的场景，诊断页面能准确标红缺失项。验收标准三：ADE一致性检查能发现windows.parquet与evaluation_summary.json之间超过阈值的偏差。

### Phase 4（可选）：在线推断与导出归档（预计3至4天）

交付物：services/inference_service.py、services/archive_service.py、services/export_service.py、pages/07_导出与归档.py、pages/08_在线推断.py。

验收标准一：在线推断页面可选择一个测试窗口，点击按钮后实时执行路由加推理加inverse_chain，在地图上展示推理结果，且结果与离线导出的windows.parquet中该窗口的预测坐标一致。验收标准二：导出与归档页面可触发当前outputs的归档操作和展示数据导出操作，完成后自动刷新run选择器。

## 九、配置管理方案

所有可变参数分为两类进行集中管理。

**第一类：算法参数。** 由现有config.py中的CFG单例管理。平台通过from config import CFG只读引用，不修改任何字段。这些参数包括L_IN、L_OUT、EPSG_UTM11N、GEO_LAT_MIN/MAX、GEO_LON_MIN/MAX、SOG_MAX等。平台代码中引用这些参数时直接使用CFG.L_IN等形式。

**第二类：平台参数。** 由 `platform/core/settings.py` 中 `PlatformSettings` 管理。字段包括 OUTPUTS_ROOT、ARCHIVE_ROOT、DEFAULT_RUN_ID、LOG_LEVEL、**MAP_CENTER_LAT/LON、MAP_DEFAULT_ZOOM**（默认值宜落在 `CFG.GEO_LAT_*` / `GEO_LON_*` 研究区中心附近，而非任意城市坐标）、MAP_HIST_COLOR / MAP_PRED_COLOR / MAP_GT_COLOR、QUERY_DEFAULT_LIMIT、CACHE_TTL_MINUTES 等。每个字段支持环境变量覆盖（`PLATFORM_*`）。全局单例 `SETTINGS = PlatformSettings()`。

Streamlit服务器配置通过.streamlit/config.toml管理，内容包括：server节设置headless = true和port = 8501；theme节设置primaryColor = "#1E88E5"（蓝色主题）和backgroundColor = "#FFFFFF"和font = "sans serif"；browser节设置gatherUsageStats = false。

## 十、日志与错误处理的统一策略

### 10.1 日志策略

所有平台模块使用Python标准logging模块。日志器命名采用层级结构：platform为根日志器，下设platform.core、platform.repos、platform.services、platform.pages、platform.components、platform.scripts等子日志器。每个模块文件顶部通过logger = logging.getLogger(__name__)获取模块级日志器（假设模块路径正确映射为platform.repos.windows_repo等形式）。

日志级别使用规范如下。DEBUG 用于详细的数据加载与查询参数（示例：`model_keys=('Cx_Fy',)`）。INFO 用于导出/加载起止。WARNING 用于缺失单个 `training_log_*.json`、单窗口发散标记等。ERROR 用于文件缺失或无法解析等影响功能的问题。

日志格式统一为"%(asctime)s [%(levelname)s] %(name)s: %(message)s"，时间格式为"%Y-%m-%d %H:%M:%S"。日志仅输出到stdout，由Streamlit服务器或Docker收集，不写入文件（避免在容器中产生无限增长的日志文件）。

### 10.2 错误处理策略

页面级错误处理模式为：每个页面的主逻辑包裹在try-except块中。对于数据文件不存在（FileNotFoundError），使用st.warning展示引导消息（如"请先运行展示数据导出脚本：python -m platform.scripts.export_all"），然后st.stop()终止页面渲染。对于数据文件损坏（pyarrow.ArrowInvalid、json.JSONDecodeError），使用st.error展示错误消息和修复建议，logger.exception记录堆栈。对于其他未预期异常（Exception），使用st.error("发生未知错误，请查看控制台日志")，logger.exception记录完整堆栈。

Repos层错误处理模式为：所有数据加载函数在内部不捕获异常（让异常冒泡到页面层处理），但在返回空结果时记录DEBUG日志。唯一例外是query_windows函数，在Parquet文件不存在时返回空DataFrame而非抛出异常（因为该函数可能在展示数据尚未生成时被调用）。

Services层错误处理模式为：计算逻辑中的除零风险使用安全除法（分母加epsilon或条件判断）。指标计算中的NaN传播使用np.nanmean等nan安全函数。模型推理中的张量形状不匹配使用assert校验并在失败时抛出ValueError附带详细的形状信息。

导出脚本错误处理模式为：对每个窗口的处理包裹在try-except中，单个窗口失败不中断整体导出，而是记录WARNING日志并继续处理下一个窗口。导出完成后在manifest.json中记录n_errors字段表示失败窗口数。若失败比例超过5%，脚本以非零退出码结束并打印ERROR级别的汇总信息。
