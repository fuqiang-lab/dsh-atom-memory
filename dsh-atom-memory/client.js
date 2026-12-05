window.__ModuleLoader__.load({
  id: 'dsh-atom-memory',
  factory(require) {
    const React = require('react');
    const h = React.createElement;

    const API_BASE = '/api/atom-memory';
    const CONFIRM_PHRASE = '确认替换';

    const ZH_DICT = {
      nav: '记忆',
      title: '原子记忆',
      scopeLabel: '作用域',
      scopeLoading: '读取中…',
      scopeUnavailable: '不可用',
      backendUnavailable: '记忆后端当前不可用。',
      backendDetailFallback: '后端未提供详细信息。',
      backendMissingDeps: '记忆后端缺少 Python 依赖：{packages}。运行 {command} 后重启 DSH 即可启用记忆。',
      dismiss: '关闭提示',
      healthError: '无法读取后端状态：{message}',
      tabsLabel: '记忆页面切换',
      tabProfile: '画像',
      tabMemories: '记忆管理',
      tabGraph: '图谱',
      tabBackup: '保存与恢复',
      tabBackend: '记忆后端',
      backendExplainer: '记忆后端用两个模型：抽取模型把对话抽成原子事实，向量模型把事实转向量。留空时抽取模型用 DSH 当前配置的默认模型；向量模型用本地哈希向量，检索质量会明显下降。',
      backendExtractionHeading: '事实抽取',
      backendEmbeddingHeading: '向量模型',
      backendModeEndpoint: '当前：使用自定义端点 {endpoint}',
      backendModeDsh: '当前：DSH 默认模型 {provider} / {model}',
      backendModeDshUnavailable: '当前：DSH 默认模型不可用，已降级为本地启发式抽取（质量最低，会记录无用内容）',
      backendModeHeuristic: '当前：本地启发式抽取（不调用模型，质量最低）',
      backendEndpointLabel: '端点',
      backendEndpointPlaceholder: 'https://api.deepseek.com/v1',
      backendEndpointHint: '只填到版本路径，插件自动补 /chat/completions 或 /embeddings。',
      backendModelLabel: '模型',
      backendModelPlaceholder: 'deepseek-chat',
      backendApiKeyLabel: 'API Key',
      backendApiKeySet: '已设置。留空保存表示保持当前值或回落到插件配置。',
      backendDimensionLabel: '向量维度',
      backendDimensionHint: '必须与向量模型一致：text-embedding-3-small 为 1536，bge-m3 为 1024。',
      backendSave: '保存并重启后端',
      backendSaving: '保存中…',
      backendSaved: '✓ 已保存，记忆后端已按新配置重启。',
      backendSaveError: '保存失败：{message}',
      backendLoadError: '读取记忆后端设置失败：{message}',
      backendClearHint: '留空保存即清除该项覆盖，回落到插件配置。',
      backendPluginConfig: '插件配置：{value}',
      backendPluginConfigEmpty: '插件配置：未设置',
      backendModelsFetch: '读取模型列表',
      backendModelsFetching: '读取中…',
      backendModelsPlaceholder: '从列表选择模型…',
      backendModelsSelectLabel: '选择模型',
      backendModelsLoaded: '已读取 {count} 个模型。',
      backendModelsEmpty: '端点没有返回任何模型。',
      backendModelsNeedEndpoint: '先填写端点，才能读取模型列表。',
      backendModelsError: '读取模型列表失败：{message}',
      backendLocalHeading: '本地向量模型',
      backendLocalExplain: '端点留空时可用内置本地模型：完全离线、不需要 API Key，质量接近在线小模型。未安装时继续用本地哈希向量。需要 onnxruntime 才能推理：pip install onnxruntime。',
      backendLocalInstalled: '已安装：{path}（模型 {dim} 维，许可证 {license}）',
      backendLocalMissing: '未安装，缺少：{missing}',
      backendLocalDownload: '下载模型',
      backendLocalDownloading: '下载中…',
      backendLocalDownloaded: '✓ 模型已下载并通过校验，重启后端后生效。',
      backendLocalDownloadError: '下载失败：{message}',
      backendLocalActive: '当前向量模型：{kind}',
      backendLocalActiveWhy: '（{detail}）',
      backendLocalSourceLabel: '下载源',
      backendLocalSourceAuto: '自动（依次尝试）',
      backendLocalSourceCustom: '自定义下载链接',
      backendLocalSourceUrlLabel: '下载目录链接',
      backendLocalSourceUrlHint: '填到仓库目录、末尾保留 / ；例：https://modelscope.cn/models/BAAI/bge-small-zh-v1.5/resolve/master/',
      backendLocalSourceActive: '上次从 {source} 下载',
      backendLocalSourceBases: '下载地址：{bases}',
      backendLocalSourceError: '下载源配置有问题：{message}',
      backendLocalSourceUrlInactive: '自定义链接只在选择「自定义下载链接」时生效；「自动」按清单顺序尝试（镜像 → 官方）。',
      backendReembed: '重算全部向量',
      backendReembedding: '重算中…',
      backendReembedConfirm: '确认重算',
      backendReembedConfirmHint: '将按当前向量模型重算全部记忆与实体的向量，记忆较多时可能持续几分钟；中途不要关闭页面。',
      backendReembedDone: '✓ 已重算 {memories} 条记忆、{entities} 个实体的向量。',
      backendReembedError: '重算失败：{message}',
      backendDepsHeading: 'Python 运行环境',
      backendDepsExplain: '插件自管一个 Python 环境（默认 ~/.dsh/atom-memory/pyenv），缺 jieba / sqlite-vec / PyYAML / onnxruntime 时自动安装，不需要手动 pip install；装好后可用「检查并安装依赖」修复。',
      backendDepsReady: '就绪：{python}（{mode}）',
      backendDepsNoOnnx: '；onnxruntime 未装，本地向量模型不可用',
      backendDepsMissing: '缺少：{missing}',
      backendDepsInstall: '检查并安装依赖',
      backendDepsInstalling: '安装中…',
      backendDepsDone: '✓ 依赖已就绪，后端已重启。',
      backendDepsError: '安装失败：{message}',
      loading: '加载中…',
      save: '保存',
      saving: '保存中…',
      cancel: '取消',
      edit: '编辑',
      delete: '删除',
      search: '搜索',
      previous: '上一页',
      next: '下一页',
      pageInfo: '第 {page} / {pages} 页 · 共 {total} 条',
      count: '共 {total} 条',
      close: '关闭',

      profileExplainer: '在这里写下你的身份、偏好、约束和背景。保存后，系统会在后台把它拆解为原子事实；画像记忆默认全局生效。',
      profileAria: '用户画像内容',
      profilePlaceholder: '我叫张三，是后端工程师，偏好简洁回答。我对花生过敏，不要推荐含花生的食物。',
      profileQuickAdd: '快捷添加：',
      profileChipIdentity: '身份',
      profileChipPreference: '偏好',
      profileChipConstraint: '约束',
      profileChipBackground: '背景',
      profileTemplateIdentity: '身份：我是……',
      profileTemplatePreference: '偏好：我希望……',
      profileTemplateConstraint: '约束：不要……',
      profileTemplateBackground: '背景：……',
      profileSave: '保存到记忆',
      profileSaving: '保存中…',
      profileSaved: '✓ 已保存',
      profileAsyncNote: '记忆将在数秒内生效，可在下方列表直接编辑或删除',
      profileRowActions: '画像条目操作',
      profileEditAria: '编辑画像条目',
      profileDeleteConfirm: '删除这条画像？',
      profileUpdated: '已保存画像修改。',
      profileDeleted: '已删除这条画像，实体关联已同步清理。',
      profileUpdateError: '保存失败：{message}',
      profileDeleteError: '删除失败：{message}',
      profileNote: '后端提示：{note}',
      profileSaveError: '保存失败：{message}',
      profileListTitle: '已有画像',
      profileListRefresh: '刷新画像',
      profileEmpty: '还没有画像记忆。',
      profileLoadError: '画像加载失败：{message}',

      manageSearchPlaceholder: '搜索记忆内容',
      manageSearchAria: '搜索记忆',
      manageTypeFilter: '按类型筛选',
      manageSourceFilter: '按来源筛选',
      manageStatusFilter: '按状态筛选',
      managePageSize: '每页条数',
      manageGraph: '图谱',
      manageAllTypes: '全部类型',
      manageAllSources: '全部来源',
      manageAllStatuses: '全部状态',
      manageEmpty: '没有符合条件的记忆。',
      manageLoadError: '记忆加载失败：{message}',
      manageUpdated: '已保存修改。',
      manageDeleted: '已删除，实体关联已同步清理。',
      manageDeleteConfirm: '确认删除？',
      manageDeleteError: '删除失败：{message}',
      manageUpdateError: '保存失败：{message}',
      manageEditAria: '编辑记忆内容',
      manageRowActions: '记忆操作',
      typeAtomicFact: '原子事实',
      typeLesson: '经验教训',
      typeProcedural: '程序性记忆',
      sourceManual: '手动',
      sourceAuto: '自动抽取',
      statusNormal: '正常',
      statusSuperseded: '已被取代',
      statusExpired: '已过期',
      statusForgotten: '已遗忘',
      statusAria: '状态：{status}',

      graphBanner: '此视图展示实体共现关系，用于理解记忆的关联结构。它不支持关系推理（如「谁的上司是谁」），仅用于浏览。',
      graphAria: '实体共现关系图',
      graphRefresh: '刷新图谱',
      graphLoadError: '图谱加载失败：{message}',
      graphEmpty: '还没有可展示的实体。',
      graphTruncated: '仅展示前 {count} 个实体',
      graphSummary: '{nodes} 个实体 · {edges} 条关联',
      graphSelectHint: '点击节点查看该实体的关联记忆。',
      graphPanelTitle: '实体详情',
      graphMentionCount: '提及 {count} 次',
      graphMemoryIds: '关联记忆 ID',
      graphNoMemoryIds: '没有关联记忆。',
      graphClosePanel: '关闭实体详情',
      graphEntityAria: '查看实体 {name}',
      graphEdgeTitle: '共同出现在 {count} 条记忆中',
      entityPerson: '人物',
      entityOrg: '组织',
      entityProduct: '产品',
      entityTool: '工具',
      entityProject: '项目',
      entityPlace: '地点',
      entityEvent: '事件',
      entityOther: '其他',

      backupExportTitle: '导出记忆',
      backupPrivacy: '导出文件包含你的个人记忆，请妥善保管，不要分享给不可信的人。',
      backupAck: '我已了解',
      backupAckRequired: '请先勾选「我已了解」再导出。',
      backupIncludeVectors: '包含向量',
      backupIncludeVectorsHint: '包含向量便于直接恢复；不包含可将文件缩小约 95%，但导入时可能需要重新计算向量。',
      backupExport: '导出',
      backupExporting: '导出中…',
      backupExportStarted: '已开始下载导出文件。',
      backupExportError: '导出失败：{message}',
      backupImportTitle: '导入记忆',
      backupChooseFile: '选择快照文件',
      backupFileInputAria: '选择记忆快照文件',
      backupNoFile: '尚未选择文件。',
      backupFileSize: '文件大小：{size}',
      backupFileTooLarge: '文件大小超过上限（{max} MB），后端可能拒绝导入。',
      backupModeLegend: '导入模式',
      backupModeMerge: '合并',
      backupModeMergeRisk: '低风险：按去重追加，保留现有记忆',
      backupModeReplace: '替换',
      backupModeReplaceRisk: '高风险：清空当前账号的全部记忆后导入',
      backupSelectMode: '请选择导入模式。',
      backupReplaceWarning: '⚠ 替换模式将删除当前账号下的所有记忆，且不可恢复。',
      backupConfirmHint: '请输入「{phrase}」以确认替换',
      backupConfirmPlaceholder: '确认替换',
      backupConfirmAria: '输入确认短语',
      backupImport: '导入',
      backupImporting: '导入中…',
      backupImportReport: '导入 {imported} 条，跳过重复 {skipped} 条，失败 {failed} 条，用时 {ms} ms',
      backupImportError: '导入失败：{message}',
    };

    const EN_DICT = {
      nav: 'Memory',
      title: 'Atom Memory',
      scopeLabel: 'Scope',
      scopeLoading: 'Loading…',
      scopeUnavailable: 'Unavailable',
      backendUnavailable: 'The memory backend is currently unavailable.',
      backendDetailFallback: 'No further details were provided.',
      backendMissingDeps: 'The memory backend is missing Python packages: {packages}. Run {command} and restart DSH to enable memory.',
      dismiss: 'Dismiss notice',
      healthError: 'Could not read backend status: {message}',
      tabsLabel: 'Memory page tabs',
      tabProfile: 'Profile',
      tabMemories: 'Memories',
      tabGraph: 'Graph',
      tabBackup: 'Backup & Restore',
      tabBackend: 'Backend',
      backendExplainer: 'The memory backend uses two models: an extraction model that turns conversation into atomic facts, and an embedding model that turns facts into vectors. Left empty, extraction uses the model DSH is configured with and embeddings fall back to local hash vectors, which noticeably degrades recall.',
      backendExtractionHeading: 'Fact extraction',
      backendEmbeddingHeading: 'Embeddings',
      backendModeEndpoint: 'Active: custom endpoint {endpoint}',
      backendModeDsh: 'Active: DSH default model {provider} / {model}',
      backendModeDshUnavailable: 'Active: the DSH default model is unavailable, so extraction fell back to the local heuristic (lowest quality; it records useless content)',
      backendModeHeuristic: 'Active: local heuristic extraction (no model call; lowest quality)',
      backendEndpointLabel: 'Endpoint',
      backendEndpointPlaceholder: 'https://api.deepseek.com/v1',
      backendEndpointHint: 'Stop at the version path; the plugin appends /chat/completions or /embeddings.',
      backendModelLabel: 'Model',
      backendModelPlaceholder: 'deepseek-chat',
      backendApiKeyLabel: 'API key',
      backendApiKeySet: 'A key is stored. Saving an empty value keeps it or falls back to the plugin config.',
      backendDimensionLabel: 'Vector dimension',
      backendDimensionHint: 'Must match the embedding model: text-embedding-3-small is 1536, bge-m3 is 1024.',
      backendSave: 'Save and restart backend',
      backendSaving: 'Saving…',
      backendSaved: '✓ Saved; the memory backend restarted with the new settings.',
      backendSaveError: 'Could not save: {message}',
      backendLoadError: 'Could not read backend settings: {message}',
      backendClearHint: 'Save an empty value to clear that override and fall back to the plugin config.',
      backendPluginConfig: 'Plugin config: {value}',
      backendPluginConfigEmpty: 'Plugin config: not set',
      backendModelsFetch: 'Load model list',
      backendModelsFetching: 'Loading…',
      backendModelsPlaceholder: 'Pick a model from the list…',
      backendModelsSelectLabel: 'Pick a model',
      backendModelsLoaded: 'Loaded {count} models.',
      backendModelsEmpty: 'The endpoint returned no models.',
      backendModelsNeedEndpoint: 'Fill in the endpoint first.',
      backendModelsError: 'Could not load the model list: {message}',
      backendLocalHeading: 'Local embedding model',
      backendLocalExplain: 'With no endpoint set, a bundled local model can embed offline: no API key, quality close to a small hosted model. Without it, local hash vectors are used. Inference needs onnxruntime: pip install onnxruntime.',
      backendLocalInstalled: 'Installed: {path} ({dim}-dim model, {license} license)',
      backendLocalMissing: 'Not installed; missing: {missing}',
      backendLocalDownload: 'Download model',
      backendLocalDownloading: 'Downloading…',
      backendLocalDownloaded: '✓ The model was downloaded and verified; restart the backend to use it.',
      backendLocalDownloadError: 'Could not download: {message}',
      backendLocalActive: 'Active embedding model: {kind}',
      backendLocalActiveWhy: ' ({detail})',
      backendLocalSourceLabel: 'Download source',
      backendLocalSourceAuto: 'Auto (try each in order)',
      backendLocalSourceCustom: 'Custom download URL',
      backendLocalSourceUrlLabel: 'Download directory URL',
      backendLocalSourceUrlHint: 'Point at the repository directory and keep the trailing slash, e.g. https://huggingface.co/BAAI/bge-small-zh-v1.5/resolve/main/',
      backendLocalSourceActive: 'Last downloaded from {source}',
      backendLocalSourceBases: 'Download URLs: {bases}',
      backendLocalSourceError: 'Download source problem: {message}',
      backendLocalSourceUrlInactive: 'The custom URL is only used with "Custom download URL"; Auto follows the registry order (mirror → official).',
      backendReembed: 'Re-embed everything',
      backendReembedding: 'Re-embedding…',
      backendReembedConfirm: 'Confirm re-embed',
      backendReembedConfirmHint: 'Every memory and entity vector will be recomputed with the active model. On a large store this can take minutes; keep this page open.',
      backendReembedDone: '✓ Re-embedded {memories} memories and {entities} entities.',
      backendReembedError: 'Could not re-embed: {message}',
      backendDepsHeading: 'Python runtime',
      backendDepsExplain: 'The plugin owns a Python environment (default ~/.dsh/atom-memory/pyenv) and installs jieba / sqlite-vec / PyYAML / onnxruntime automatically — no manual pip install. Use "Check and install" to repair it.',
      backendDepsReady: 'Ready: {python} ({mode})',
      backendDepsNoOnnx: '; onnxruntime is missing, so the local embedding model is unavailable',
      backendDepsMissing: 'Missing: {missing}',
      backendDepsInstall: 'Check and install',
      backendDepsInstalling: 'Installing…',
      backendDepsDone: '✓ Dependencies are ready; the backend restarted.',
      backendDepsError: 'Could not install: {message}',
      loading: 'Loading…',
      save: 'Save',
      saving: 'Saving…',
      cancel: 'Cancel',
      edit: 'Edit',
      delete: 'Delete',
      search: 'Search',
      previous: 'Previous',
      next: 'Next',
      pageInfo: 'Page {page} / {pages} · {total} total',
      count: '{total} total',
      close: 'Close',

      profileExplainer: 'Write your identity, preferences, constraints, and background here. After saving, the system breaks the text into atomic facts in the background; profile memories apply globally by default.',
      profileAria: 'Profile text',
      profilePlaceholder: "I'm Alex, a backend engineer, and I prefer concise answers. I'm allergic to peanuts, so do not recommend food containing peanuts.",
      profileQuickAdd: 'Quick add:',
      profileChipIdentity: 'Identity',
      profileChipPreference: 'Preference',
      profileChipConstraint: 'Constraint',
      profileChipBackground: 'Background',
      profileTemplateIdentity: 'Identity: I am …',
      profileTemplatePreference: 'Preference: I prefer …',
      profileTemplateConstraint: 'Constraint: Do not …',
      profileTemplateBackground: 'Background: …',
      profileSave: 'Save to memory',
      profileSaving: 'Saving…',
      profileSaved: '✓ Saved',
      profileAsyncNote: 'Memories take effect within a few seconds; edit or delete them in the list below.',
      profileRowActions: 'Profile entry actions',
      profileEditAria: 'Edit profile entry',
      profileDeleteConfirm: 'Delete this entry?',
      profileUpdated: 'Profile entry saved.',
      profileDeleted: 'Entry deleted; its entity links were cleaned up.',
      profileUpdateError: 'Could not save: {message}',
      profileDeleteError: 'Could not delete: {message}',
      profileNote: 'Backend note: {note}',
      profileSaveError: 'Could not save: {message}',
      profileListTitle: 'Existing profile memories',
      profileListRefresh: 'Refresh profile',
      profileEmpty: 'No profile memories yet.',
      profileLoadError: 'Could not load profile: {message}',

      manageSearchPlaceholder: 'Search memory content',
      manageSearchAria: 'Search memories',
      manageTypeFilter: 'Filter by type',
      manageSourceFilter: 'Filter by source',
      manageStatusFilter: 'Filter by status',
      managePageSize: 'Rows per page',
      manageGraph: 'Graph',
      manageAllTypes: 'All types',
      manageAllSources: 'All sources',
      manageAllStatuses: 'All statuses',
      manageEmpty: 'No memories match these filters.',
      manageLoadError: 'Could not load memories: {message}',
      manageUpdated: 'Changes saved.',
      manageDeleted: 'Deleted; entity links were cleaned up.',
      manageDeleteConfirm: 'Delete this memory?',
      manageDeleteError: 'Could not delete: {message}',
      manageUpdateError: 'Could not save: {message}',
      manageEditAria: 'Edit memory content',
      manageRowActions: 'Memory actions',
      typeAtomicFact: 'Atomic fact',
      typeLesson: 'Lesson',
      typeProcedural: 'Procedural memory',
      sourceManual: 'Manual',
      sourceAuto: 'Auto-extracted',
      statusNormal: 'Normal',
      statusSuperseded: 'Superseded',
      statusExpired: 'Expired',
      statusForgotten: 'Forgotten',
      statusAria: 'Status: {status}',

      graphBanner: 'This view shows entity co-occurrence, which helps you understand how memories are connected. It does not support relational reasoning (such as "who is whose manager") and is for browsing only.',
      graphAria: 'Entity co-occurrence graph',
      graphRefresh: 'Refresh graph',
      graphLoadError: 'Could not load graph: {message}',
      graphEmpty: 'No entities to display yet.',
      graphTruncated: 'Showing the first {count} entities',
      graphSummary: '{nodes} entities · {edges} links',
      graphSelectHint: 'Click a node to see that entity\'s linked memories.',
      graphPanelTitle: 'Entity details',
      graphMentionCount: 'Mentioned {count} times',
      graphMemoryIds: 'Linked memory IDs',
      graphNoMemoryIds: 'No linked memories.',
      graphClosePanel: 'Close entity details',
      graphEntityAria: 'View entity {name}',
      graphEdgeTitle: 'Co-occurs in {count} memories',
      entityPerson: 'Person',
      entityOrg: 'Organization',
      entityProduct: 'Product',
      entityTool: 'Tool',
      entityProject: 'Project',
      entityPlace: 'Place',
      entityEvent: 'Event',
      entityOther: 'Other',

      backupExportTitle: 'Export memories',
      backupPrivacy: 'The exported file contains your personal memories. Keep it safe and do not share it with anyone you do not trust.',
      backupAck: 'I understand',
      backupAckRequired: 'Tick "I understand" before exporting.',
      backupIncludeVectors: 'Include vectors',
      backupIncludeVectorsHint: 'Including vectors makes restoration direct. Excluding them shrinks the file by about 95%, but importing may need to recompute vectors.',
      backupExport: 'Export',
      backupExporting: 'Exporting…',
      backupExportStarted: 'Your export download has started.',
      backupExportError: 'Export failed: {message}',
      backupImportTitle: 'Import memories',
      backupChooseFile: 'Choose a snapshot file',
      backupFileInputAria: 'Choose a memory snapshot file',
      backupNoFile: 'No file selected.',
      backupFileSize: 'File size: {size}',
      backupFileTooLarge: 'The file exceeds the {max} MB limit; the backend may reject the import.',
      backupModeLegend: 'Import mode',
      backupModeMerge: 'Merge',
      backupModeMergeRisk: 'Low risk: de-duplicate and append, keeping existing memories',
      backupModeReplace: 'Replace',
      backupModeReplaceRisk: 'High risk: delete all memories in this account, then import',
      backupSelectMode: 'Choose an import mode.',
      backupReplaceWarning: '⚠ Replace mode deletes all memories in this account and cannot be undone.',
      backupConfirmHint: 'Type "{phrase}" to confirm replacement',
      backupConfirmPlaceholder: '确认替换',
      backupConfirmAria: 'Type the confirmation phrase',
      backupImport: 'Import',
      backupImporting: 'Importing…',
      backupImportReport: 'Imported {imported}, skipped duplicates {skipped}, failed {failed} in {ms} ms',
      backupImportError: 'Import failed: {message}',
    };

    const ENTITY_COLORS = {
      person: '#4E79A7',
      org: '#F28E2B',
      product: '#59A14F',
      tool: '#B07AA1',
      project: '#E15759',
      place: '#76B7B2',
      event: '#EDC948',
      other: '#8A8A8A',
    };

    const ENTITY_LABEL_KEYS = {
      person: 'entityPerson',
      org: 'entityOrg',
      product: 'entityProduct',
      tool: 'entityTool',
      project: 'entityProject',
      place: 'entityPlace',
      event: 'entityEvent',
      other: 'entityOther',
    };

    const TYPE_LABEL_KEYS = {
      atomic_fact: 'typeAtomicFact',
      lesson: 'typeLesson',
      procedural: 'typeProcedural',
      procedural_memory: 'typeProcedural',
    };

    const SOURCE_LABEL_KEYS = {
      manual: 'sourceManual',
      user_manual: 'sourceManual',
      auto: 'sourceAuto',
      auto_extracted: 'sourceAuto',
    };

    const STATUS_LABEL_KEYS = {
      normal: 'statusNormal',
      superseded: 'statusSuperseded',
      expired: 'statusExpired',
      forgotten: 'statusForgotten',
    };

    const S = {
      page: {
        width: '100%',
        maxWidth: 720,
        margin: '0 auto',
        display: 'flex',
        flexDirection: 'column',
        gap: 16,
        boxSizing: 'border-box',
        color: 'var(--dsw-alias-label-primary)',
        fontSize: 13,
        lineHeight: 1.55,
      },
      header: {
        display: 'flex',
        flexDirection: 'column',
        gap: 10,
      },
      headerRow: {
        display: 'flex',
        alignItems: 'baseline',
        justifyContent: 'space-between',
        gap: 12,
        flexWrap: 'wrap',
      },
      title: {
        margin: 0,
        fontSize: 14,
        fontWeight: 600,
        lineHeight: 1.3,
      },
      scope: {
        color: 'var(--dsw-alias-label-secondary)',
        fontSize: 12,
        lineHeight: 1.5,
        overflowWrap: 'anywhere',
      },
      tabs: {
        display: 'flex',
        gap: 8,
        flexWrap: 'wrap',
        paddingBottom: 12,
        borderBottom: '1px solid var(--dsw-alias-border-l1)',
      },
      panel: {
        display: 'flex',
        flexDirection: 'column',
        gap: 16,
        minWidth: 0,
      },
      stack: {
        display: 'flex',
        flexDirection: 'column',
        gap: 12,
        minWidth: 0,
      },
      card: {
        display: 'flex',
        flexDirection: 'column',
        gap: 10,
        padding: 14,
        borderRadius: 12,
        border: '1px solid var(--dsw-alias-border-l1)',
        background: 'var(--dsw-alias-bg-layer-1)',
        minWidth: 0,
        boxSizing: 'border-box',
      },
      subheading: {
        margin: 0,
        fontSize: 14,
        fontWeight: 600,
        lineHeight: 1.35,
      },
      paragraph: {
        margin: 0,
        color: 'var(--dsw-alias-label-secondary)',
        lineHeight: 1.55,
      },
      secondary: {
        color: 'var(--dsw-alias-label-secondary)',
        fontSize: 12,
        lineHeight: 1.55,
      },
      label: {
        display: 'block',
        fontSize: 13,
        fontWeight: 600,
        lineHeight: 1.5,
      },
      input: {
        width: '100%',
        boxSizing: 'border-box',
        padding: '8px 10px',
        borderRadius: 8,
        border: '1px solid var(--dsw-alias-border-l2)',
        background: 'var(--dsw-alias-bg-layer-1)',
        color: 'var(--dsw-alias-label-primary)',
        font: 'inherit',
        fontSize: 13,
        lineHeight: 1.55,
      },
      select: {
        width: 'auto',
        minWidth: 110,
        boxSizing: 'border-box',
        padding: '6px 8px',
        borderRadius: 8,
        border: '1px solid var(--dsw-alias-border-l2)',
        background: 'var(--dsw-alias-bg-layer-1)',
        color: 'var(--dsw-alias-label-primary)',
        font: 'inherit',
        fontSize: 13,
        lineHeight: 1.55,
      },
      button: {
        padding: '6px 12px',
        borderRadius: 8,
        border: '1px solid var(--dsw-alias-border-l2)',
        background: 'var(--dsw-alias-bg-layer-1)',
        color: 'var(--dsw-alias-label-primary)',
        cursor: 'pointer',
        font: 'inherit',
        fontSize: 13,
        lineHeight: 1.4,
      },
      primaryButton: {
        padding: '6px 12px',
        borderRadius: 8,
        border: '1px solid var(--dsw-alias-brand-primary)',
        background: 'var(--dsw-alias-brand-primary)',
        color: '#fff',
        cursor: 'pointer',
        font: 'inherit',
        fontSize: 13,
        lineHeight: 1.4,
      },
      toolbar: {
        display: 'flex',
        gap: 8,
        flexWrap: 'wrap',
        alignItems: 'center',
      },
      searchInput: {
        flex: '1 1 220px',
        minWidth: 160,
      },
      row: {
        display: 'flex',
        flexDirection: 'column',
        gap: 8,
        padding: 12,
        borderRadius: 10,
        border: '1px solid var(--dsw-alias-border-l1)',
        background: 'var(--dsw-alias-bg-layer-1)',
        minWidth: 0,
        boxSizing: 'border-box',
      },
      rowHeader: {
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        gap: 8,
        flexWrap: 'wrap',
      },
      statusWrap: {
        display: 'flex',
        alignItems: 'center',
        gap: 6,
        flexWrap: 'wrap',
      },
      rowActions: {
        display: 'flex',
        alignItems: 'center',
        gap: 6,
        flexWrap: 'wrap',
        justifyContent: 'flex-end',
      },
      meta: {
        color: 'var(--dsw-alias-label-secondary)',
        fontSize: 12,
        lineHeight: 1.5,
        overflowWrap: 'anywhere',
      },
      memoryText: {
        whiteSpace: 'pre-wrap',
        overflowWrap: 'anywhere',
        lineHeight: 1.55,
      },
      empty: {
        padding: 20,
        borderRadius: 8,
        border: '1px dashed var(--dsw-alias-border-l2)',
        color: 'var(--dsw-alias-label-secondary)',
        textAlign: 'center',
        fontSize: 12,
      },
      listHeader: {
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        gap: 8,
        flexWrap: 'wrap',
      },
      listHeaderRight: {
        display: 'flex',
        alignItems: 'center',
        gap: 8,
        flexWrap: 'wrap',
      },
      checkRow: {
        display: 'flex',
        alignItems: 'flex-start',
        gap: 8,
        cursor: 'pointer',
        lineHeight: 1.55,
      },
      radioRow: {
        display: 'flex',
        alignItems: 'flex-start',
        gap: 8,
        cursor: 'pointer',
        lineHeight: 1.55,
      },
      radioText: {
        display: 'flex',
        flexDirection: 'column',
        gap: 1,
        minWidth: 0,
      },
      actionsRow: {
        display: 'flex',
        alignItems: 'center',
        gap: 8,
        flexWrap: 'wrap',
      },
      editBox: {
        display: 'flex',
        flexDirection: 'column',
        gap: 8,
        padding: 10,
        borderRadius: 8,
        border: '1px solid var(--dsw-alias-border-l2)',
        background: 'var(--dsw-alias-bg-layer-2)',
        boxSizing: 'border-box',
      },
      successBox: {
        display: 'flex',
        flexDirection: 'column',
        gap: 4,
        padding: '8px 10px',
        borderRadius: 8,
        border: '1px solid var(--dsw-alias-state-success-primary)',
        background: 'var(--dsw-alias-bg-layer-2)',
      },
      srOnly: {
        position: 'absolute',
        width: 1,
        height: 1,
        padding: 0,
        margin: -1,
        overflow: 'hidden',
        clip: 'rect(0, 0, 0, 0)',
        whiteSpace: 'nowrap',
        border: 0,
      },
      graphRow: {
        display: 'flex',
        gap: 16,
        alignItems: 'flex-start',
        flexWrap: 'wrap',
      },
      graphStage: {
        flex: '1 1 420px',
        minWidth: 0,
        maxWidth: 640,
      },
      graphSvg: {
        display: 'block',
        width: '100%',
        height: 'auto',
        maxWidth: 640,
        borderRadius: 12,
        border: '1px solid var(--dsw-alias-border-l1)',
        background: 'var(--dsw-alias-bg-layer-1)',
        overflow: 'visible',
      },
      graphPanel: {
        flex: '1 1 220px',
        minWidth: 200,
        display: 'flex',
        flexDirection: 'column',
        gap: 8,
        padding: 12,
        borderRadius: 12,
        border: '1px solid var(--dsw-alias-border-l1)',
        background: 'var(--dsw-alias-bg-layer-1)',
        boxSizing: 'border-box',
      },
      graphPanelHeader: {
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        gap: 8,
      },
      mono: {
        margin: 0,
        paddingLeft: 18,
        fontFamily: 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace',
        fontSize: 12,
        lineHeight: 1.55,
        overflowWrap: 'anywhere',
      },
      noticeRow: {
        display: 'flex',
        alignItems: 'flex-start',
        gap: 8,
        width: '100%',
        boxSizing: 'border-box',
      },
      noticeBody: {
        flex: '1 1 auto',
        minWidth: 0,
      },
      noticeDismiss: {
        flex: 'none',
        border: '1px solid var(--dsw-alias-border-l2)',
        background: 'transparent',
        color: 'var(--dsw-alias-label-secondary)',
        borderRadius: 6,
        cursor: 'pointer',
        fontSize: 14,
        lineHeight: 1,
        padding: '4px 7px',
      },
    };

    const EMPTY_MODEL_LIST = Object.freeze({ loading: false, models: [], error: '', note: '' });

    function buttonStyle(primary, disabled) {
      const base = primary ? S.primaryButton : S.button;
      if (!disabled) return base;
      return Object.assign({}, base, { opacity: 0.55, cursor: 'not-allowed' });
    }

    function tabButtonStyle(active) {
      if (!active) return S.button;
      return Object.assign({}, S.button, {
        background: 'var(--dsw-alias-bg-layer-2)',
        borderColor: 'var(--dsw-alias-brand-primary)',
        color: 'var(--dsw-alias-brand-primary)',
      });
    }

    async function readJson(response) {
      try {
        return await response.json();
      } catch (error) {
        return null;
      }
    }

    function serverMessage(body) {
      if (!body || !body.error) return '';
      if (typeof body.error === 'string') return body.error;
      if (typeof body.error.message === 'string' && body.error.message) return body.error.message;
      if (typeof body.error.code === 'string' && body.error.code) return body.error.code;
      return '';
    }

    function errorMessage(error) {
      if (error && typeof error.message === 'string' && error.message) return error.message;
      return String(error || 'Unknown error');
    }

    function buildApiUrl(params) {
      const query = new URLSearchParams();
      if (params) {
        Object.keys(params).forEach(function (key) {
          const value = params[key];
          if (value === undefined || value === null || value === '') return;
          query.set(key, String(value));
        });
      }
      const suffix = query.toString();
      return API_BASE + (suffix ? '?' + suffix : '');
    }

    async function apiGet(params) {
      const response = await fetch(buildApiUrl(params), {
        method: 'GET',
        credentials: 'same-origin',
        headers: { accept: 'application/json' },
      });
      const body = await readJson(response);
      if (!response.ok) throw new Error(serverMessage(body) || 'HTTP ' + response.status);
      if (!body || body.ok !== true) throw new Error(serverMessage(body) || 'Request failed');
      return body;
    }

    async function apiPost(payload) {
      const response = await fetch(API_BASE, {
        method: 'POST',
        credentials: 'same-origin',
        headers: {
          accept: 'application/json',
          'content-type': 'application/json',
        },
        body: JSON.stringify(payload),
      });
      const body = await readJson(response);
      if (!response.ok) throw new Error(serverMessage(body) || 'HTTP ' + response.status);
      if (!body || body.ok !== true) throw new Error(serverMessage(body) || 'Request failed');
      return body;
    }

    function snapshotFilename() {
      const now = new Date();
      const pad = function (value) { return String(value).padStart(2, '0'); };
      return 'atom-memory-snapshot-' + now.getFullYear() + '-' + pad(now.getMonth() + 1) + '-' + pad(now.getDate()) + '.json';
    }

    async function downloadSnapshot(includeVectors) {
      const response = await fetch(API_BASE + '?action=export&include_vectors=' + (includeVectors ? '1' : '0'), {
        method: 'GET',
        credentials: 'same-origin',
      });
      if (!response.ok) {
        const body = await readJson(response);
        throw new Error(serverMessage(body) || 'HTTP ' + response.status);
      }
      const blob = await response.blob();
      if (blob.size <= 65536) {
        let envelope = null;
        try {
          envelope = JSON.parse(await blob.text());
        } catch (error) {
          envelope = null;
        }
        if (envelope && envelope.ok === false) {
          throw new Error(serverMessage(envelope) || 'Export failed');
        }
      }
      const objectUrl = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = objectUrl;
      anchor.download = snapshotFilename();
      anchor.rel = 'noopener';
      anchor.style.display = 'none';
      document.body.appendChild(anchor);
      anchor.click();
      document.body.removeChild(anchor);
      setTimeout(function () {
        URL.revokeObjectURL(objectUrl);
      }, 1000);
    }

    async function importSnapshotFile(file, mode, confirmed) {
      const response = await fetch(API_BASE + '?action=import&mode=' + encodeURIComponent(mode) + '&confirm=' + (confirmed ? 'true' : 'false'), {
        method: 'POST',
        credentials: 'same-origin',
        headers: {
          'content-type': 'application/octet-stream',
          'x-atom-memory-filename': file.name,
        },
        body: file,
      });
      const body = await readJson(response);
      if (!response.ok) throw new Error(serverMessage(body) || 'HTTP ' + response.status);
      if (!body || body.ok !== true) throw new Error(serverMessage(body) || 'Request failed');
      return body;
    }

    function toPositiveInt(value, fallback) {
      const number = Number(value);
      return Number.isFinite(number) && number > 0 ? Math.floor(number) : fallback;
    }

    function formatDateTime(value) {
      if (value === undefined || value === null || value === '') return '';
      const date = new Date(value);
      if (Number.isNaN(date.getTime())) return String(value);
      try {
        return date.toLocaleString(undefined, {
          year: 'numeric',
          month: '2-digit',
          day: '2-digit',
          hour: '2-digit',
          minute: '2-digit',
        });
      } catch (error) {
        return date.toLocaleString();
      }
    }

    function formatBytes(bytes) {
      const value = Number(bytes);
      if (!Number.isFinite(value) || value < 0) return '';
      if (value < 1024) return value + ' B';
      const units = ['KB', 'MB', 'GB'];
      let scaled = value / 1024;
      let index = 0;
      while (scaled >= 1024 && index < units.length - 1) {
        scaled = scaled / 1024;
        index += 1;
      }
      return (scaled >= 10 ? scaled.toFixed(1) : scaled.toFixed(2)) + ' ' + units[index];
    }

    function labelled(value, keys, t, fallback) {
      const key = keys[String(value || '').toLowerCase()];
      if (key) return t(key);
      if (value === undefined || value === null || value === '') return fallback;
      return String(value);
    }

    function memoryTypeLabel(value, t) {
      return labelled(value, TYPE_LABEL_KEYS, t, '—');
    }

    function sourceLabel(value, t) {
      return labelled(value, SOURCE_LABEL_KEYS, t, '—');
    }

    function statusLabel(value, t) {
      return labelled(value, STATUS_LABEL_KEYS, t, '—');
    }

    function entityLabel(value, t) {
      return labelled(value, ENTITY_LABEL_KEYS, t, t('entityOther'));
    }

    function entityColor(value) {
      const key = String(value || '').toLowerCase();
      return ENTITY_COLORS[key] || ENTITY_COLORS.other;
    }

    function statusColor(status) {
      if (status === 'normal') return 'var(--dsw-alias-state-success-primary)';
      if (status === 'expired') return 'var(--dsw-alias-state-warn-primary)';
      if (status === 'forgotten') return 'var(--dsw-alias-state-error-primary)';
      return 'var(--dsw-alias-state-idle-primary)';
    }

    function memoryText(memory) {
      if (!memory) return '';
      const data = memory.data;
      if (data === undefined || data === null) return '';
      if (typeof data === 'string') return data;
      if (typeof data === 'object') {
        if (typeof data.text === 'string') return data.text;
        if (typeof data.content === 'string') return data.content;
        try {
          return JSON.stringify(data, null, 2);
        } catch (error) {
          return String(data);
        }
      }
      return String(data);
    }

    function truncateName(value) {
      const characters = Array.from(String(value === undefined || value === null ? '' : value));
      if (characters.length <= 12) return characters.join('');
      return characters.slice(0, 12).join('') + '…';
    }

    function graphLayout(rawNodes) {
      const nodes = Array.isArray(rawNodes) ? rawNodes.slice() : [];
      const mentions = function (node) {
        const number = Number(node && node.mention_count);
        return Number.isFinite(number) && number > 0 ? number : 0;
      };
      nodes.sort(function (a, b) {
        const difference = mentions(b) - mentions(a);
        if (difference !== 0) return difference;
        const aName = String((a && a.canonical_name) || '');
        const bName = String((b && b.canonical_name) || '');
        if (aName !== bName) return aName < bName ? -1 : 1;
        const aId = String((a && a.id) || '');
        const bId = String((b && b.id) || '');
        return aId < bId ? -1 : aId > bId ? 1 : 0;
      });
      const count = nodes.length;
      const maxMention = Math.max(1, ...nodes.map(mentions));
      const centerX = 320;
      const centerY = 210;
      const ring = 150;
      return nodes.map(function (node, index) {
        const angle = count === 1 ? 0 : (-Math.PI / 2) + ((2 * Math.PI * index) / count);
        const x = count === 1 ? centerX : centerX + ring * Math.cos(angle);
        const y = count === 1 ? centerY : centerY + ring * Math.sin(angle);
        const radius = 6 + 10 * Math.sqrt(mentions(node) / maxMention);
        return { node: node, x: x, y: y, r: radius };
      });
    }

    function Banner(props) {
      const kind = props.kind || 'info';
      const color = kind === 'error'
        ? 'var(--dsw-alias-state-error-primary)'
        : kind === 'warn'
          ? 'var(--dsw-alias-state-warn-primary)'
          : kind === 'success'
            ? 'var(--dsw-alias-state-success-primary)'
            : 'var(--dsw-alias-label-secondary)';
      return h('div', {
        role: kind === 'error' ? 'alert' : 'status',
        style: {
          border: '1px solid var(--dsw-alias-border-l2)',
          borderLeft: '3px solid ' + color,
          borderRadius: 8,
          background: 'var(--dsw-alias-bg-layer-2)',
          color: color,
          padding: '8px 10px',
          fontSize: 12,
          lineHeight: 1.55,
          whiteSpace: 'pre-wrap',
          overflowWrap: 'anywhere',
          boxSizing: 'border-box',
        },
      }, props.children);
    }

    /** One health read per page load; the composer notice only reports a known problem. */
    let backendProblemPromise = null;

    function loadBackendProblem() {
      if (!backendProblemPromise) {
        backendProblemPromise = apiGet({ action: 'health' })
          .then(function (data) {
            const backend = data && data.backend ? data.backend : null;
            return backend && backend.problem ? backend.problem : null;
          })
          .catch(function () {
            backendProblemPromise = null;
            return null;
          });
      }
      return backendProblemPromise;
    }

    function HealthNotice(props) {
      const t = props.t;
      const locale = props.locale;
      const subscribe = React.useCallback(function (callback) {
        return locale.subscribe(callback);
      }, [locale]);
      const getSnapshot = React.useCallback(function () {
        return locale.getSnapshot();
      }, [locale]);
      React.useSyncExternalStore(subscribe, getSnapshot, getSnapshot);

      const [problem, setProblem] = React.useState(null);
      const [dismissed, setDismissed] = React.useState(false);

      React.useEffect(function () {
        let alive = true;
        loadBackendProblem().then(function (next) {
          if (alive) setProblem(next);
        });
        return function () { alive = false; };
      }, []);

      if (!problem || dismissed) return null;
      const packages = Array.isArray(problem.packages) ? problem.packages.join(', ') : '';
      return h('div', { style: S.noticeRow },
        h('div', { style: S.noticeBody },
          h(Banner, { kind: 'warn' },
            t('backendMissingDeps', { packages: packages, command: problem.command })),
        ),
        h('button', {
          type: 'button',
          style: S.noticeDismiss,
          title: t('dismiss'),
          'aria-label': t('dismiss'),
          onClick: function () { setDismissed(true); },
        }, '×'),
      );
    }

    function Badge(props) {
      const color = props.color || 'var(--dsw-alias-label-secondary)';
      return h('span', {
        style: {
          display: 'inline-flex',
          alignItems: 'center',
          gap: 4,
          padding: '1px 6px',
          borderRadius: 999,
          border: '1px solid ' + color,
          color: color,
          background: 'var(--dsw-alias-bg-layer-2)',
          fontSize: 11,
          lineHeight: 1.5,
        },
      }, props.children);
    }

    function Pager(props) {
      const t = props.t;
      const total = Number(props.total) || 0;
      const pageSize = Number(props.pageSize) || 20;
      const pages = Math.max(1, Math.ceil(total / pageSize));
      const page = Math.min(Math.max(1, Number(props.page) || 1), pages);
      if (total <= 0) return null;
      const disabled = props.disabled;
      return h('div', {
        style: {
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'flex-end',
          gap: 8,
          flexWrap: 'wrap',
        },
      },
        h('button', {
          type: 'button',
          style: buttonStyle(false, disabled || page <= 1),
          disabled: disabled || page <= 1,
          onClick: function () { props.onChange(page - 1); },
        }, t('previous')),
        h('span', { style: S.secondary }, t('pageInfo', { page: page, pages: pages, total: total })),
        h('button', {
          type: 'button',
          style: buttonStyle(false, disabled || page >= pages),
          disabled: disabled || page >= pages,
          onClick: function () { props.onChange(page + 1); },
        }, t('next')),
      );
    }

    function ProfileTab(props) {
      const t = props.t;
      const disabled = props.disabled;
      const [text, setText] = React.useState('');
      const [saving, setSaving] = React.useState(false);
      const [saved, setSaved] = React.useState(false);
      const [savedNote, setSavedNote] = React.useState('');
      const [saveError, setSaveError] = React.useState('');
      const [memories, setMemories] = React.useState([]);
      const [total, setTotal] = React.useState(0);
      const [loading, setLoading] = React.useState(true);
      const [loadError, setLoadError] = React.useState('');
      const [notice, setNotice] = React.useState('');
      const [rowError, setRowError] = React.useState('');
      const [editingId, setEditingId] = React.useState(null);
      const [editText, setEditText] = React.useState('');
      const [editError, setEditError] = React.useState('');
      const [savingId, setSavingId] = React.useState(null);
      const [confirmId, setConfirmId] = React.useState(null);
      const [deletingId, setDeletingId] = React.useState(null);
      const [page, setPage] = React.useState(1);
      const [reload, setReload] = React.useState(0);
      const [focusTick, setFocusTick] = React.useState(0);
      const textareaRef = React.useRef(null);
      const pageSize = 20;

      React.useEffect(function () {
        if (focusTick === 0) return;
        const element = textareaRef.current;
        if (!element) return;
        element.focus();
        const end = element.value.length;
        try {
          element.setSelectionRange(end, end);
        } catch (error) {
          // Some embedded engines do not support selection on textarea.
        }
      }, [focusTick]);

      React.useEffect(function () {
        let alive = true;
        if (disabled) {
          setLoading(false);
          setMemories([]);
          setTotal(0);
          setLoadError(t('backendUnavailable'));
          return function () { alive = false; };
        }
        setLoading(true);
        setLoadError('');
        apiGet({ action: 'profile', page: page, page_size: pageSize })
          .then(function (data) {
            if (!alive) return;
            const list = Array.isArray(data.memories) ? data.memories : [];
            setMemories(list);
            setTotal(Number(data.total) || list.length);
          })
          .catch(function (error) {
            if (!alive) return;
            setMemories([]);
            setTotal(0);
            setLoadError(t('profileLoadError', { message: errorMessage(error) }));
          })
          .finally(function () {
            if (alive) setLoading(false);
          });
        return function () { alive = false; };
      }, [reload, page, disabled, t]);

      React.useEffect(function () {
        const pages = Math.max(1, Math.ceil(total / pageSize));
        if (page > pages) setPage(pages);
      }, [total, page]);

      function handleTextChange(event) {
        setText(event.target.value);
        if (saved) setSaved(false);
        if (saveError) setSaveError('');
      }

      function appendTemplate(template) {
        setText(function (previous) {
          const trimmed = previous.replace(/\s+$/, '');
          return trimmed ? trimmed + '\n' + template : template;
        });
        setSaved(false);
        setSaveError('');
        setFocusTick(function (value) { return value + 1; });
      }

      async function saveProfile() {
        const value = text.trim();
        if (!value || saving || disabled) return;
        setSaving(true);
        setSaved(false);
        setSavedNote('');
        setSaveError('');
        try {
          const data = await apiPost({ action: 'profile_save', text: value });
          setSaved(true);
          setSavedNote(typeof data.note === 'string' ? data.note : '');
        } catch (error) {
          setSaveError(t('profileSaveError', { message: errorMessage(error) }));
        } finally {
          setSaving(false);
        }
      }

      function startEdit(memory) {
        setEditingId(memory.id);
        setEditText(memoryText(memory));
        setEditError('');
        setConfirmId(null);
        setNotice('');
        setRowError('');
      }

      function cancelEdit() {
        setEditingId(null);
        setEditText('');
        setEditError('');
      }

      async function saveEdit(id) {
        const value = editText.trim();
        if (!value || savingId !== null || deletingId !== null || disabled) return;
        setSavingId(id);
        setEditError('');
        setRowError('');
        setNotice('');
        try {
          const data = await apiPost({ action: 'update', id: id, data: value });
          const returned = data.memory && typeof data.memory === 'object' ? data.memory : null;
          setMemories(function (previous) {
            return previous.map(function (memory) {
              if (memory.id !== id) return memory;
              const next = Object.assign({}, memory, returned || {});
              next.data = returned && returned.data !== undefined ? returned.data : value;
              return next;
            });
          });
          setEditingId(null);
          setEditText('');
          setNotice(t('profileUpdated'));
        } catch (error) {
          setEditError(t('profileUpdateError', { message: errorMessage(error) }));
        } finally {
          setSavingId(null);
        }
      }

      async function removeMemory(id) {
        if (deletingId !== null || savingId !== null || disabled) return;
        setDeletingId(id);
        setRowError('');
        setNotice('');
        try {
          await apiPost({ action: 'delete', id: id });
          setMemories(function (previous) {
            return previous.filter(function (memory) { return memory.id !== id; });
          });
          setTotal(function (previous) { return Math.max(0, Number(previous) - 1); });
          setConfirmId(null);
          setNotice(t('profileDeleted'));
        } catch (error) {
          setRowError(t('profileDeleteError', { message: errorMessage(error) }));
        } finally {
          setDeletingId(null);
        }
      }

      function requestDelete(id) {
        if (disabled || deletingId !== null || savingId !== null) return;
        setConfirmId(id);
        setEditingId(null);
        setEditText('');
        setEditError('');
        setNotice('');
        setRowError('');
      }

      const pages = Math.max(1, Math.ceil(total / pageSize));
      const currentPage = Math.min(Math.max(1, page), pages);
      const busy = savingId !== null || deletingId !== null;
      const chips = [
        { key: 'identity', label: t('profileChipIdentity'), template: t('profileTemplateIdentity') },
        { key: 'preference', label: t('profileChipPreference'), template: t('profileTemplatePreference') },
        { key: 'constraint', label: t('profileChipConstraint'), template: t('profileTemplateConstraint') },
        { key: 'background', label: t('profileChipBackground'), template: t('profileTemplateBackground') },
      ];

      return h('div', { style: S.stack },
        h('p', { style: S.paragraph }, t('profileExplainer')),
        h('textarea', {
          ref: textareaRef,
          rows: 6,
          value: text,
          onChange: handleTextChange,
          placeholder: t('profilePlaceholder'),
          'aria-label': t('profileAria'),
          disabled: disabled || saving,
          style: Object.assign({}, S.input, { resize: 'vertical', minHeight: 126 }),
        }),
        h('div', { style: S.actionsRow },
          h('span', { style: S.secondary }, t('profileQuickAdd')),
          chips.map(function (chip) {
            return h('button', {
              key: chip.key,
              type: 'button',
              style: buttonStyle(false, disabled || saving),
              disabled: disabled || saving,
              onClick: function () { appendTemplate(chip.template); },
            }, chip.label);
          }),
        ),
        h('div', { style: S.actionsRow },
          h('button', {
            type: 'button',
            style: buttonStyle(true, disabled || saving || !text.trim()),
            disabled: disabled || saving || !text.trim(),
            onClick: saveProfile,
          }, saving ? t('profileSaving') : t('profileSave')),
        ),
        saveError ? h(Banner, { kind: 'error' }, saveError) : null,
        saved ? h('div', { role: 'status', style: S.successBox },
          h('span', { style: { fontWeight: 600, color: 'var(--dsw-alias-state-success-primary)' } }, t('profileSaved')),
          h('span', { style: S.secondary }, t('profileAsyncNote')),
          savedNote ? h('span', { style: S.secondary }, t('profileNote', { note: savedNote })) : null,
        ) : null,
        h('div', { style: S.listHeader },
          h('h3', { style: S.subheading }, t('profileListTitle')),
          h('div', { style: S.listHeaderRight },
            h('span', { style: S.secondary }, t('count', { total: total })),
            h('button', {
              type: 'button',
              style: buttonStyle(false, disabled || loading),
              disabled: disabled || loading,
              onClick: function () {
                setEditingId(null);
                setConfirmId(null);
                setPage(1);
                setReload(function (value) { return value + 1; });
              },
            }, t('profileListRefresh')),
          ),
        ),
        loadError ? h(Banner, { kind: 'error' }, loadError) : null,
        rowError ? h(Banner, { kind: 'error' }, rowError) : null,
        notice ? h(Banner, { kind: 'success' }, notice) : null,
        loading && memories.length === 0 ? h('div', { style: S.empty }, t('loading')) : null,
        loading && memories.length > 0 ? h('div', { style: S.secondary }, t('loading')) : null,
        !loading && !loadError && memories.length === 0 ? h('div', { style: S.empty }, t('profileEmpty')) : null,
        memories.map(function (memory, index) {
          const isEditing = editingId === memory.id;
          const isConfirming = confirmId === memory.id;
          return h('div', { key: memory.id || 'profile-' + index, style: S.row },
            h('div', { style: S.rowHeader },
              h('div', { style: S.meta }, formatDateTime(memory.created_at) || '—'),
              isEditing ? null : h('div', {
                role: 'group',
                'aria-label': t('profileRowActions'),
                style: S.rowActions,
              },
                h('button', {
                  type: 'button',
                  style: buttonStyle(false, disabled || busy || !memory.id),
                  disabled: disabled || busy || !memory.id,
                  onClick: function () { startEdit(memory); },
                }, t('edit')),
                isConfirming
                  ? h('span', {
                    role: 'group',
                    'aria-label': t('profileDeleteConfirm'),
                    style: S.actionsRow,
                  },
                    h('span', { style: S.secondary }, t('profileDeleteConfirm')),
                    h('button', {
                      type: 'button',
                      style: buttonStyle(false, disabled || deletingId !== null),
                      disabled: disabled || deletingId !== null,
                      onClick: function () { removeMemory(memory.id); },
                    }, t('delete')),
                    h('button', {
                      type: 'button',
                      style: buttonStyle(false, disabled || deletingId !== null),
                      disabled: disabled || deletingId !== null,
                      onClick: function () { setConfirmId(null); },
                    }, t('cancel')),
                  )
                  : h('button', {
                    type: 'button',
                    style: buttonStyle(false, disabled || busy || !memory.id),
                    disabled: disabled || busy || !memory.id,
                    onClick: function () { requestDelete(memory.id); },
                  }, t('delete')),
              ),
            ),
            isEditing
              ? h('div', { style: S.editBox },
                h('textarea', {
                  rows: 4,
                  value: editText,
                  onChange: function (event) { setEditText(event.target.value); setEditError(''); },
                  'aria-label': t('profileEditAria'),
                  disabled: disabled || savingId === memory.id,
                  style: Object.assign({}, S.input, { resize: 'vertical', minHeight: 84 }),
                }),
                editError ? h(Banner, { kind: 'error' }, editError) : null,
                h('div', { style: S.actionsRow },
                  h('button', {
                    type: 'button',
                    style: buttonStyle(true, disabled || savingId === memory.id || !editText.trim()),
                    disabled: disabled || savingId === memory.id || !editText.trim(),
                    onClick: function () { saveEdit(memory.id); },
                  }, savingId === memory.id ? t('saving') : t('save')),
                  h('button', {
                    type: 'button',
                    style: buttonStyle(false, disabled || savingId === memory.id),
                    disabled: disabled || savingId === memory.id,
                    onClick: cancelEdit,
                  }, t('cancel')),
                ),
              )
              : h('div', { style: S.memoryText }, memoryText(memory)),
          );
        }),
        total > pageSize ? h(Pager, {
          page: currentPage,
          pageSize: pageSize,
          total: total,
          t: t,
          disabled: disabled || loading,
          onChange: setPage,
        }) : null,
      );
    }

    function ManageTab(props) {
      const t = props.t;
      const disabled = props.disabled;
      const onOpenGraph = props.onOpenGraph;
      const [searchInput, setSearchInput] = React.useState('');
      const [appliedQuery, setAppliedQuery] = React.useState('');
      const [type, setType] = React.useState('');
      const [source, setSource] = React.useState('');
      const [status, setStatus] = React.useState('');
      const [pageSize, setPageSize] = React.useState(20);
      const [page, setPage] = React.useState(1);
      const [items, setItems] = React.useState([]);
      const [total, setTotal] = React.useState(0);
      const [loading, setLoading] = React.useState(true);
      const [error, setError] = React.useState('');
      const [notice, setNotice] = React.useState('');
      const [editingId, setEditingId] = React.useState(null);
      const [editText, setEditText] = React.useState('');
      const [editError, setEditError] = React.useState('');
      const [savingId, setSavingId] = React.useState(null);
      const [confirmId, setConfirmId] = React.useState(null);
      const [deletingId, setDeletingId] = React.useState(null);
      const [reload, setReload] = React.useState(0);

      const typeOptions = [
        { value: '', label: t('manageAllTypes') },
        { value: 'atomic_fact', label: t('typeAtomicFact') },
        { value: 'lesson', label: t('typeLesson') },
        { value: 'procedural', label: t('typeProcedural') },
      ];
      const sourceOptions = [
        { value: '', label: t('manageAllSources') },
        { value: 'manual', label: t('sourceManual') },
        { value: 'auto', label: t('sourceAuto') },
      ];
      const statusOptions = [
        { value: '', label: t('manageAllStatuses') },
        { value: 'normal', label: t('statusNormal') },
        { value: 'superseded', label: t('statusSuperseded') },
        { value: 'expired', label: t('statusExpired') },
        { value: 'forgotten', label: t('statusForgotten') },
      ];
      const pageSizeOptions = [10, 20, 50, 100];

      React.useEffect(function () {
        let alive = true;
        if (disabled) {
          setLoading(false);
          setItems([]);
          setTotal(0);
          setError(t('backendUnavailable'));
          return function () { alive = false; };
        }
        setLoading(true);
        setError('');
        apiGet({
          action: 'list',
          page: page,
          page_size: pageSize,
          query: appliedQuery,
          type: type,
          source: source,
          status: status,
        })
          .then(function (data) {
            if (!alive) return;
            setItems(Array.isArray(data.items) ? data.items : []);
            setTotal(Number(data.total) || 0);
          })
          .catch(function (requestError) {
            if (!alive) return;
            setItems([]);
            setTotal(0);
            setError(t('manageLoadError', { message: errorMessage(requestError) }));
          })
          .finally(function () {
            if (alive) setLoading(false);
          });
        return function () { alive = false; };
      }, [page, pageSize, appliedQuery, type, source, status, reload, disabled, t]);

      React.useEffect(function () {
        const pages = Math.max(1, Math.ceil(total / pageSize));
        if (page > pages) setPage(pages);
      }, [total, pageSize, page]);

      function applySearch() {
        setAppliedQuery(searchInput.trim());
        setPage(1);
        setReload(function (value) { return value + 1; });
        setNotice('');
      }

      function startEdit(memory) {
        setEditingId(memory.id);
        setEditText(memoryText(memory));
        setEditError('');
        setConfirmId(null);
        setNotice('');
      }

      function cancelEdit() {
        setEditingId(null);
        setEditText('');
        setEditError('');
      }

      async function saveEdit(id) {
        if (!editText.trim() || savingId !== null || disabled) return;
        setSavingId(id);
        setEditError('');
        try {
          const data = await apiPost({ action: 'update', id: id, data: editText });
          const returned = data.memory && typeof data.memory === 'object' ? data.memory : null;
          setItems(function (previous) {
            return previous.map(function (memory) {
              if (memory.id !== id) return memory;
              const next = Object.assign({}, memory, returned || {});
              next.data = returned && returned.data !== undefined ? returned.data : editText;
              return next;
            });
          });
          setEditingId(null);
          setEditText('');
          setError('');
          setNotice(t('manageUpdated'));
        } catch (error) {
          setEditError(t('manageUpdateError', { message: errorMessage(error) }));
        } finally {
          setSavingId(null);
        }
      }

      async function removeMemory(id) {
        if (deletingId !== null || disabled) return;
        setDeletingId(id);
        setError('');
        setNotice('');
        try {
          await apiPost({ action: 'delete', id: id });
          setItems(function (previous) {
            return previous.filter(function (memory) { return memory.id !== id; });
          });
          setTotal(function (previous) { return Math.max(0, Number(previous) - 1); });
          setConfirmId(null);
          setNotice(t('manageDeleted'));
          if (items.length === 1 && page > 1) setPage(page - 1);
        } catch (error) {
          setError(t('manageDeleteError', { message: errorMessage(error) }));
        } finally {
          setDeletingId(null);
        }
      }

      function requestDelete(memory) {
        if (disabled || deletingId !== null) return;
        if (memory.status === 'normal') {
          setConfirmId(memory.id);
          setEditingId(null);
          setNotice('');
          return;
        }
        removeMemory(memory.id);
      }

      const pages = Math.max(1, Math.ceil(total / pageSize));

      return h('div', { style: S.stack },
        h('div', { style: S.toolbar },
          h('input', {
            type: 'search',
            value: searchInput,
            onChange: function (event) { setSearchInput(event.target.value); },
            onKeyDown: function (event) {
              if (event.key === 'Enter') {
                event.preventDefault();
                applySearch();
              }
            },
            placeholder: t('manageSearchPlaceholder'),
            'aria-label': t('manageSearchAria'),
            disabled: disabled,
            style: Object.assign({}, S.input, S.searchInput),
          }),
          h('button', {
            type: 'button',
            style: buttonStyle(false, disabled || loading),
            disabled: disabled || loading,
            onClick: applySearch,
          }, t('search')),
          h('select', {
            value: type,
            'aria-label': t('manageTypeFilter'),
            disabled: disabled,
            onChange: function (event) { setType(event.target.value); setPage(1); },
            style: S.select,
          }, typeOptions.map(function (option) {
            return h('option', { key: option.value || 'all-types', value: option.value }, option.label);
          })),
          h('select', {
            value: source,
            'aria-label': t('manageSourceFilter'),
            disabled: disabled,
            onChange: function (event) { setSource(event.target.value); setPage(1); },
            style: S.select,
          }, sourceOptions.map(function (option) {
            return h('option', { key: option.value || 'all-sources', value: option.value }, option.label);
          })),
          h('select', {
            value: status,
            'aria-label': t('manageStatusFilter'),
            disabled: disabled,
            onChange: function (event) { setStatus(event.target.value); setPage(1); },
            style: S.select,
          }, statusOptions.map(function (option) {
            return h('option', { key: option.value || 'all-statuses', value: option.value }, option.label);
          })),
          h('select', {
            value: pageSize,
            'aria-label': t('managePageSize'),
            disabled: disabled,
            onChange: function (event) {
              const size = Number(event.target.value);
              setPageSize(Number.isFinite(size) && size > 0 ? size : 20);
              setPage(1);
            },
            style: S.select,
          }, pageSizeOptions.map(function (size) {
            return h('option', { key: size, value: size }, String(size));
          })),
          h('button', {
            type: 'button',
            style: buttonStyle(false, false),
            onClick: onOpenGraph,
          }, t('manageGraph')),
        ),
        error ? h(Banner, { kind: 'error' }, error) : null,
        notice ? h(Banner, { kind: 'success' }, notice) : null,
        loading && items.length === 0 ? h('div', { style: S.empty }, t('loading')) : null,
        loading && items.length > 0 ? h('div', { style: S.secondary }, t('loading')) : null,
        !loading && !error && items.length === 0 ? h('div', { style: S.empty }, t('manageEmpty')) : null,
        items.map(function (memory) {
          const isEditing = editingId === memory.id;
          const isConfirming = confirmId === memory.id;
          const statusText = statusLabel(memory.status, t);
          const dotColor = statusColor(memory.status);
          const metadata = [
            formatDateTime(memory.created_at) || '—',
            memoryTypeLabel(memory.memory_type, t),
            sourceLabel(memory.source, t),
          ].join(' · ');
          return h('div', { key: memory.id, style: S.row },
            h('div', { style: S.rowHeader },
              h('div', { style: S.statusWrap },
                h('span', {
                  'aria-hidden': true,
                  style: {
                    width: 8,
                    height: 8,
                    borderRadius: '50%',
                    background: dotColor,
                    display: 'inline-block',
                    flex: '0 0 auto',
                  },
                }),
                h('span', { style: S.srOnly }, t('statusAria', { status: statusText })),
                memory.status && memory.status !== 'normal'
                  ? h(Badge, { color: 'var(--dsw-alias-state-warn-primary)' }, statusText)
                  : null,
              ),
              isEditing ? null : h('div', {
                role: 'group',
                'aria-label': t('manageRowActions'),
                style: S.rowActions,
              },
                h('button', {
                  type: 'button',
                  style: buttonStyle(false, disabled || savingId !== null || deletingId !== null),
                  disabled: disabled || savingId !== null || deletingId !== null,
                  onClick: function () { startEdit(memory); },
                }, t('edit')),
                isConfirming
                  ? h('span', {
                    role: 'group',
                    'aria-label': t('manageDeleteConfirm'),
                    style: { display: 'inline-flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' },
                  },
                    h('span', { style: S.secondary }, t('manageDeleteConfirm')),
                    h('button', {
                      type: 'button',
                      style: buttonStyle(false, disabled || deletingId !== null),
                      disabled: disabled || deletingId !== null,
                      onClick: function () { removeMemory(memory.id); },
                    }, t('delete')),
                    h('button', {
                      type: 'button',
                      style: buttonStyle(false, disabled || deletingId !== null),
                      disabled: disabled || deletingId !== null,
                      onClick: function () { setConfirmId(null); },
                    }, t('cancel')),
                  )
                  : h('button', {
                    type: 'button',
                    style: buttonStyle(false, disabled || deletingId !== null || savingId !== null),
                    disabled: disabled || deletingId !== null || savingId !== null,
                    onClick: function () { requestDelete(memory); },
                  }, t('delete')),
              ),
            ),
            isEditing
              ? h('div', { style: S.editBox },
                h('textarea', {
                  rows: 4,
                  value: editText,
                  onChange: function (event) { setEditText(event.target.value); setEditError(''); },
                  'aria-label': t('manageEditAria'),
                  disabled: disabled || savingId === memory.id,
                  style: Object.assign({}, S.input, { resize: 'vertical', minHeight: 84 }),
                }),
                editError ? h(Banner, { kind: 'error' }, editError) : null,
                h('div', { style: S.actionsRow },
                  h('button', {
                    type: 'button',
                    style: buttonStyle(true, disabled || savingId === memory.id || !editText.trim()),
                    disabled: disabled || savingId === memory.id || !editText.trim(),
                    onClick: function () { saveEdit(memory.id); },
                  }, savingId === memory.id ? t('saving') : t('save')),
                  h('button', {
                    type: 'button',
                    style: buttonStyle(false, disabled || savingId === memory.id),
                    disabled: disabled || savingId === memory.id,
                    onClick: cancelEdit,
                  }, t('cancel')),
                ),
              )
              : h('div', { style: S.memoryText }, memoryText(memory)),
            h('div', { style: S.meta }, metadata),
          );
        }),
        total > 0 ? h(Pager, {
          page: Math.min(page, pages),
          pageSize: pageSize,
          total: total,
          t: t,
          disabled: disabled || loading,
          onChange: setPage,
        }) : null,
      );
    }

    function GraphTab(props) {
      const t = props.t;
      const disabled = props.disabled;
      const maxNodes = props.maxNodes;
      const [graph, setGraph] = React.useState(null);
      const [loading, setLoading] = React.useState(true);
      const [error, setError] = React.useState('');
      const [selectedId, setSelectedId] = React.useState(null);
      const [reload, setReload] = React.useState(0);

      React.useEffect(function () {
        let alive = true;
        if (disabled) {
          setGraph(null);
          setLoading(false);
          setError(t('backendUnavailable'));
          return function () { alive = false; };
        }
        setLoading(true);
        setError('');
        apiGet({ action: 'graph', max_nodes: maxNodes })
          .then(function (data) {
            if (!alive) return;
            setGraph(data);
            setSelectedId(null);
          })
          .catch(function (requestError) {
            if (!alive) return;
            setGraph(null);
            setError(t('graphLoadError', { message: errorMessage(requestError) }));
          })
          .finally(function () {
            if (alive) setLoading(false);
          });
        return function () { alive = false; };
      }, [maxNodes, reload, disabled, t]);

      const layout = React.useMemo(function () {
        return graphLayout(graph && Array.isArray(graph.nodes) ? graph.nodes : []);
      }, [graph]);
      const edges = graph && Array.isArray(graph.edges) ? graph.edges : [];
      const positions = new Map();
      layout.forEach(function (item) { positions.set(String(item.node.id), item); });
      const selectedItem = selectedId === null
        ? null
        : layout.find(function (item) { return String(item.node.id) === String(selectedId); }) || null;
      const selectedNode = selectedItem ? selectedItem.node : null;
      const selectedMemoryIds = selectedNode && Array.isArray(selectedNode.memory_ids) ? selectedNode.memory_ids : [];
      const truncated = graph && graph.truncated === true;

      function selectNode(node) {
        setSelectedId(String(node.id));
      }

      return h('div', { style: S.stack },
        h(Banner, { kind: 'info' }, t('graphBanner')),
        h('div', { style: S.listHeader },
          h('div', { style: S.listHeaderRight },
            graph && Array.isArray(graph.nodes)
              ? h('span', { style: S.secondary }, t('graphSummary', { nodes: graph.nodes.length, edges: edges.length }))
              : null,
            truncated ? h('span', { style: S.secondary }, t('graphTruncated', { count: layout.length })) : null,
          ),
          h('button', {
            type: 'button',
            style: buttonStyle(false, disabled || loading),
            disabled: disabled || loading,
            onClick: function () { setReload(function (value) { return value + 1; }); },
          }, t('graphRefresh')),
        ),
        error ? h(Banner, { kind: 'error' }, error) : null,
        loading && !graph ? h('div', { style: S.empty }, t('loading')) : null,
        !loading && !error && layout.length === 0 ? h('div', { style: S.empty }, t('graphEmpty')) : null,
        layout.length === 0 ? null : h('div', { style: S.graphRow },
          h('div', { style: S.graphStage },
            h('svg', {
              viewBox: '0 0 640 420',
              role: 'group',
              'aria-label': t('graphAria'),
              style: S.graphSvg,
            },
              edges.map(function (edge, index) {
                const from = positions.get(String(edge.source_id));
                const to = positions.get(String(edge.target_id));
                if (!from || !to) return null;
                const weight = Math.max(1, Number(edge.weight) || 1);
                const width = 1 + 2 * Math.log2(weight);
                return h('line', {
                  key: String(edge.source_id) + '-' + String(edge.target_id) + '-' + index,
                  x1: from.x,
                  y1: from.y,
                  x2: to.x,
                  y2: to.y,
                  stroke: 'var(--dsw-alias-border-l2)',
                  strokeWidth: width,
                  opacity: 0.35,
                }, h('title', null, t('graphEdgeTitle', { count: weight })));
              }),
              layout.map(function (item, index) {
                const node = item.node;
                const selected = selectedId !== null && String(node.id) === String(selectedId);
                const name = String(node.canonical_name === undefined || node.canonical_name === null ? '' : node.canonical_name);
                return h('g', {
                  key: String(node.id) + '-' + index,
                  role: 'button',
                  tabIndex: 0,
                  'aria-label': t('graphEntityAria', { name: name }),
                  onClick: function () { selectNode(node); },
                  onKeyDown: function (event) {
                    if (event.key === 'Enter' || event.key === ' ') {
                      event.preventDefault();
                      selectNode(node);
                    }
                  },
                  style: { cursor: 'pointer', outline: 'none' },
                },
                  h('title', null, name),
                  h('circle', {
                    cx: item.x,
                    cy: item.y,
                    r: item.r,
                    fill: entityColor(node.entity_type),
                    stroke: selected ? 'var(--dsw-alias-brand-primary)' : 'var(--dsw-alias-bg-base)',
                    strokeWidth: selected ? 3 : 1.5,
                  }),
                  h('text', {
                    x: item.x,
                    y: item.y + item.r + 13,
                    textAnchor: 'middle',
                    fontSize: 10,
                    fill: 'var(--dsw-alias-label-primary)',
                    pointerEvents: 'none',
                  }, truncateName(name)),
                );
              }),
            ),
          ),
          h('aside', { style: S.graphPanel },
            selectedNode
              ? h(React.Fragment, null,
                h('div', { style: S.graphPanelHeader },
                  h('h4', { style: { margin: 0, fontSize: 13, fontWeight: 600, lineHeight: 1.35, overflowWrap: 'anywhere' } }, t('graphPanelTitle')),
                  h('button', {
                    type: 'button',
                    style: buttonStyle(false, false),
                    onClick: function () { setSelectedId(null); },
                    'aria-label': t('graphClosePanel'),
                  }, t('close')),
                ),
                h('div', { style: { fontWeight: 600, overflowWrap: 'anywhere' } }, String(selectedNode.canonical_name || '')),
                h('div', { style: S.statusWrap },
                  h(Badge, { color: entityColor(selectedNode.entity_type) }, entityLabel(selectedNode.entity_type, t)),
                  h('span', { style: S.secondary }, t('graphMentionCount', { count: Number(selectedNode.mention_count) || 0 })),
                ),
                h('div', { style: S.label }, t('graphMemoryIds')),
                selectedMemoryIds.length > 0
                  ? h('ul', { style: S.mono }, selectedMemoryIds.map(function (memoryId, index) {
                    return h('li', { key: String(memoryId) + '-' + index }, String(memoryId));
                  }))
                  : h('p', { style: S.secondary }, t('graphNoMemoryIds')),
              )
              : h('p', { style: S.secondary }, t('graphSelectHint')),
          ),
        ),
      );
    }

    function BackupTab(props) {
      const t = props.t;
      const disabled = props.disabled;
      const config = props.config;
      const importMaxMB = props.importMaxMB;
      const defaultVectors = !config || config.export_include_vectors_default !== false;
      const [privacyAck, setPrivacyAck] = React.useState(false);
      const [includeVectors, setIncludeVectors] = React.useState(defaultVectors);
      const [exporting, setExporting] = React.useState(false);
      const [exportMessage, setExportMessage] = React.useState('');
      const [exportError, setExportError] = React.useState('');
      const [file, setFile] = React.useState(null);
      const [mode, setMode] = React.useState('');
      const [confirmText, setConfirmText] = React.useState('');
      const [importing, setImporting] = React.useState(false);
      const [report, setReport] = React.useState(null);
      const [importError, setImportError] = React.useState('');
      const fileInputRef = React.useRef(null);
      const maxBytes = importMaxMB * 1024 * 1024;
      const tooLarge = Boolean(file && file.size > maxBytes);

      React.useEffect(function () {
        setIncludeVectors(defaultVectors);
      }, [defaultVectors]);

      async function runExport() {
        if (disabled || exporting || !privacyAck) return;
        setExporting(true);
        setExportMessage('');
        setExportError('');
        try {
          await downloadSnapshot(includeVectors);
          setExportMessage(t('backupExportStarted'));
        } catch (error) {
          setExportError(t('backupExportError', { message: errorMessage(error) }));
        } finally {
          setExporting(false);
        }
      }

      function handleFileChange(event) {
        const selected = event.target.files && event.target.files.length > 0 ? event.target.files[0] : null;
        setFile(selected);
        setReport(null);
        setImportError('');
      }

      async function runImport() {
        if (disabled || importing || !file || !mode) return;
        if (mode === 'replace' && confirmText !== CONFIRM_PHRASE) return;
        setImporting(true);
        setImportError('');
        setReport(null);
        try {
          const data = await importSnapshotFile(file, mode, mode === 'replace');
          setReport(data.report && typeof data.report === 'object' ? data.report : {});
          setConfirmText('');
          setFile(null);
          if (fileInputRef.current) fileInputRef.current.value = '';
        } catch (error) {
          setImportError(t('backupImportError', { message: errorMessage(error) }));
        } finally {
          setImporting(false);
        }
      }

      const exportDisabled = disabled || !privacyAck || exporting;
      const importDisabled = disabled || importing || !file || !mode || (mode === 'replace' && confirmText !== CONFIRM_PHRASE);
      const reportImported = report ? Number(report.imported) || 0 : 0;
      const reportSkipped = report ? Number(report.skipped_duplicate) || 0 : 0;
      const reportFailed = report ? Number(report.failed) || 0 : 0;
      const reportDuration = report ? Number(report.duration_ms) || 0 : 0;

      return h('div', { style: S.stack },
        h('div', { style: S.card },
          h('h3', { style: S.subheading }, t('backupExportTitle')),
          h(Banner, { kind: 'warn' }, t('backupPrivacy')),
          h('label', { style: S.checkRow },
            h('input', {
              type: 'checkbox',
              checked: privacyAck,
              onChange: function (event) { setPrivacyAck(event.target.checked); },
              style: { accentColor: 'var(--dsw-alias-brand-primary)', marginTop: 3 },
            }),
            h('span', null, t('backupAck')),
          ),
          h('label', { style: S.checkRow },
            h('input', {
              type: 'checkbox',
              checked: includeVectors,
              onChange: function (event) { setIncludeVectors(event.target.checked); },
              disabled: disabled || exporting,
              style: { accentColor: 'var(--dsw-alias-brand-primary)', marginTop: 3 },
            }),
            h('span', null, t('backupIncludeVectors')),
          ),
          h('p', { style: S.secondary }, t('backupIncludeVectorsHint')),
          h('div', { style: S.actionsRow },
            h('button', {
              type: 'button',
              style: buttonStyle(true, exportDisabled),
              disabled: exportDisabled,
              onClick: runExport,
            }, exporting ? t('backupExporting') : t('backupExport')),
            !privacyAck ? h('span', { style: S.secondary }, t('backupAckRequired')) : null,
          ),
          exportMessage ? h(Banner, { kind: 'success' }, exportMessage) : null,
          exportError ? h(Banner, { kind: 'error' }, exportError) : null,
        ),
        h('div', { style: S.card },
          h('h3', { style: S.subheading }, t('backupImportTitle')),
          h('label', { style: S.stack },
            h('span', { style: S.label }, t('backupChooseFile')),
            h('input', {
              ref: fileInputRef,
              type: 'file',
              accept: 'application/json,.json',
              onChange: handleFileChange,
              disabled: disabled || importing,
              'aria-label': t('backupFileInputAria'),
              style: S.input,
            }),
          ),
          h('p', { style: S.secondary }, file ? t('backupFileSize', { size: formatBytes(file.size) }) : t('backupNoFile')),
          tooLarge ? h(Banner, { kind: 'warn' }, t('backupFileTooLarge', { max: importMaxMB })) : null,
          h('fieldset', {
            style: {
              display: 'flex',
              flexDirection: 'column',
              gap: 8,
              margin: 0,
              padding: 0,
              border: 'none',
              minWidth: 0,
            },
          },
            h('legend', { style: S.label }, t('backupModeLegend')),
            h('label', { style: S.radioRow },
              h('input', {
                type: 'radio',
                name: 'atom-memory-import-mode',
                value: 'merge',
                checked: mode === 'merge',
                onChange: function () { setMode('merge'); setImportError(''); setReport(null); },
                disabled: disabled || importing,
                style: { accentColor: 'var(--dsw-alias-brand-primary)', marginTop: 3 },
              }),
              h('span', { style: S.radioText },
                h('span', { style: { fontWeight: 600 } }, t('backupModeMerge')),
                h('span', { style: S.secondary }, t('backupModeMergeRisk')),
              ),
            ),
            h('label', { style: S.radioRow },
              h('input', {
                type: 'radio',
                name: 'atom-memory-import-mode',
                value: 'replace',
                checked: mode === 'replace',
                onChange: function () { setMode('replace'); setImportError(''); setReport(null); },
                disabled: disabled || importing,
                style: { accentColor: 'var(--dsw-alias-brand-primary)', marginTop: 3 },
              }),
              h('span', { style: S.radioText },
                h('span', { style: { fontWeight: 600 } }, t('backupModeReplace')),
                h('span', { style: S.secondary }, t('backupModeReplaceRisk')),
              ),
            ),
          ),
          !mode ? h('p', { style: S.secondary }, t('backupSelectMode')) : null,
          mode === 'replace' ? h('div', { style: S.stack },
            h(Banner, { kind: 'warn' }, t('backupReplaceWarning')),
            h('label', { style: S.stack },
              h('span', { style: S.label }, t('backupConfirmHint', { phrase: CONFIRM_PHRASE })),
              h('input', {
                type: 'text',
                value: confirmText,
                onChange: function (event) { setConfirmText(event.target.value); },
                placeholder: t('backupConfirmPlaceholder'),
                'aria-label': t('backupConfirmAria'),
                autoComplete: 'off',
                disabled: disabled || importing,
                style: S.input,
              }),
            ),
          ) : null,
          h('div', { style: S.actionsRow },
            h('button', {
              type: 'button',
              style: buttonStyle(true, importDisabled),
              disabled: importDisabled,
              onClick: runImport,
            }, importing ? t('backupImporting') : t('backupImport')),
          ),
          importError ? h(Banner, { kind: 'error' }, importError) : null,
          report ? h(Banner, { kind: reportFailed > 0 ? 'warn' : 'success' },
            t('backupImportReport', {
              imported: reportImported,
              skipped: reportSkipped,
              failed: reportFailed,
              ms: reportDuration,
            }),
          ) : null,
        ),
      );
    }

    function BackendTab(props) {
      const t = props.t;
      const [view, setView] = React.useState(null);
      const [loading, setLoading] = React.useState(true);
      const [loadError, setLoadError] = React.useState('');
      const [saving, setSaving] = React.useState(false);
      const [note, setNote] = React.useState('');
      const [saveError, setSaveError] = React.useState('');
      const [draft, setDraft] = React.useState({
        side_llm_endpoint: '',
        side_llm_model: '',
        side_llm_api_key: '',
        embedding_endpoint: '',
        embedding_model: '',
        embedding_dim: '',
        embedding_api_key: '',
        local_embedding_source: 'auto',
        local_embedding_source_url: '',
      });

      const [modelLists, setModelLists] = React.useState({
        side_llm: EMPTY_MODEL_LIST,
        embedding: EMPTY_MODEL_LIST,
      });

      const [deps, setDeps] = React.useState(null);
      const [depsBusy, setDepsBusy] = React.useState(false);
      const [depsNote, setDepsNote] = React.useState('');
      const [depsError, setDepsError] = React.useState('');
      const [localModel, setLocalModel] = React.useState(null);
      const [localBusy, setLocalBusy] = React.useState(false);
      const [localNote, setLocalNote] = React.useState('');
      const [localError, setLocalError] = React.useState('');
      const [reembedArmed, setReembedArmed] = React.useState(false);
      const [reembedding, setReembedding] = React.useState(false);
      const [reembedNote, setReembedNote] = React.useState('');

      function patchModelList(target, patch) {
        setModelLists(function (current) {
          const next = Object.assign({}, current);
          next[target] = Object.assign({}, EMPTY_MODEL_LIST, current[target], patch);
          return next;
        });
      }

      // Draft endpoint when the user typed one, else the endpoint in effect: an
      // empty field falls back to the plugin config on save, so probing that is
      // the same endpoint the backend will use.
      function targetEndpoint(target) {
        const typed = String(draft[target + '_endpoint'] || '').trim();
        if (typed) return typed;
        const effective = view && view[target] ? view[target].endpoint : '';
        return String(effective || '').trim();
      }

      function loadModels(target) {
        const endpoint = targetEndpoint(target);
        if (!endpoint) {
          patchModelList(target, { error: t('backendModelsNeedEndpoint'), models: [] });
          return;
        }
        patchModelList(target, { loading: true, error: '', note: '', models: [] });
        apiPost({
          action: 'models_list',
          target: target,
          endpoint: endpoint,
          api_key: draft[target + '_api_key'] || '',
        })
          .then(function (data) {
            const models = Array.isArray(data.models) ? data.models.map(String) : [];
            patchModelList(target, {
              loading: false,
              error: '',
              models: models,
              note: models.length
                ? t('backendModelsLoaded', { count: models.length })
                : t('backendModelsEmpty'),
            });
          })
          .catch(function (error) {
            patchModelList(target, {
              loading: false,
              error: t('backendModelsError', { message: errorMessage(error) }),
              models: [],
              note: '',
            });
          });
      }

      function applyView(next) {
        setView(next);
        const saved = next && next.saved ? next.saved : {};
        setDraft({
          side_llm_endpoint: String(saved.side_llm_endpoint || ''),
          side_llm_model: String(saved.side_llm_model || ''),
          side_llm_api_key: '',
          embedding_endpoint: String(saved.embedding_endpoint || ''),
          embedding_model: String(saved.embedding_model || ''),
          embedding_dim: saved.embedding_dim === undefined || saved.embedding_dim === null
            ? ''
            : String(saved.embedding_dim),
          embedding_api_key: '',
          local_embedding_source: String(saved.local_embedding_source || 'auto'),
          local_embedding_source_url: String(saved.local_embedding_source_url || ''),
        });
      }

      React.useEffect(function () {
        let alive = true;
        setLoading(true);
        apiGet({ action: 'backend' })
          .then(function (data) {
            if (!alive) return;
            applyView(data && data.backend ? data.backend : null);
            setLoadError('');
          })
          .catch(function (error) {
            if (!alive) return;
            setView(null);
            setLoadError(t('backendLoadError', { message: errorMessage(error) }));
          })
          .finally(function () {
            if (alive) setLoading(false);
          });
        // The local model status is informational: a sidecar that cannot report
        // it must not block editing the endpoints.
        apiGet({ action: 'deps' })
          .then(function (data) {
            if (alive) setDeps(data && data.deps ? data.deps : null);
          })
          .catch(function () {});
        apiGet({ action: 'local_model' })
          .then(function (data) {
            if (alive) setLocalModel(data && data.local_model ? data.local_model : null);
          })
          .catch(function () {});
        return function () { alive = false; };
      }, []);

      function update(key, value) {
        setDraft(function (current) {
          const next = Object.assign({}, current);
          next[key] = value;
          return next;
        });
        // A list read from the previous endpoint offers ids that endpoint does
        // not serve; drop it instead of keeping a stale dropdown around.
        const staleList = key.endsWith('_endpoint')
          ? key.slice(0, -'_endpoint'.length)
          : key.endsWith('_api_key')
            ? key.slice(0, -'_api_key'.length)
            : '';
        if (staleList) patchModelList(staleList, EMPTY_MODEL_LIST);
        setNote('');
        setSaveError('');
      }

      function save() {
        setSaving(true);
        setSaveError('');
        setNote('');
        apiPost(Object.assign({ action: 'backend_save' }, draft))
          .then(function (data) {
            applyView(data && data.backend ? data.backend : null);
            setNote(t('backendSaved'));
          })
          .catch(function (error) {
            setSaveError(t('backendSaveError', { message: errorMessage(error) }));
          })
          .finally(function () { setSaving(false); });
      }

      function installPythonDeps() {
        setDepsBusy(true);
        setDepsError('');
        setDepsNote('');
        apiPost({ action: 'deps_install' })
          .then(function (data) {
            setDeps(data && data.deps ? data.deps : null);
            setDepsNote(t('backendDepsDone'));
          })
          .catch(function (error) {
            setDepsError(t('backendDepsError', { message: errorMessage(error) }));
          })
          .finally(function () { setDepsBusy(false); });
      }

      function depsLine() {
        if (!deps) return '';
        if (deps.ok) {
          return t('backendDepsReady', {
            python: deps.python || '—',
            mode: deps.mode || '—',
          }) + (deps.onnxruntime ? '' : t('backendDepsNoOnnx'));
        }
        const missing = Array.isArray(deps.missing) ? deps.missing : [];
        return t('backendDepsMissing', { missing: missing.length ? missing.join(', ') : '—' });
      }

      function downloadLocalModel() {
        setLocalBusy(true);
        setLocalError('');
        setLocalNote('');
        apiPost({
          action: 'local_model_download',
          source: draft.local_embedding_source || 'auto',
          source_url: draft.local_embedding_source_url || '',
        })
          .then(function (data) {
            setLocalModel(data && data.local_model ? data.local_model : null);
            setLocalNote(t('backendLocalDownloaded'));
          })
          .catch(function (error) {
            setLocalError(t('backendLocalDownloadError', { message: errorMessage(error) }));
          })
          .finally(function () { setLocalBusy(false); });
      }

      function reembed() {
        // Two-step: re-embedding touches every row, so the first click only warns.
        if (!reembedArmed) {
          setReembedArmed(true);
          setReembedNote('');
          return;
        }
        setReembedArmed(false);
        setReembedding(true);
        apiPost({ action: 'backend_reembed' })
          .then(function (data) {
            const report = (data && data.report) || {};
            setReembedNote(t('backendReembedDone', {
              memories: String(report.memories ?? 0),
              entities: String(report.entities ?? 0),
            }));
          })
          .catch(function (error) {
            setReembedNote(t('backendReembedError', { message: errorMessage(error) }));
          })
          .finally(function () { setReembedding(false); });
      }

      function field(key, label, placeholder, extra) {
        const options = extra || {};
        return h('label', { key: key, style: S.stack },
          h('span', { style: S.label }, label),
          h('input', {
            style: S.input,
            type: options.type || 'text',
            value: draft[key] || '',
            placeholder: placeholder || '',
            inputMode: options.inputMode,
            'aria-label': label,
            onChange: function (event) { update(key, event.target.value); },
          }),
          options.hint ? h('span', { style: S.secondary }, options.hint) : null,
        );
      }

      function pluginValue(key, fallback) {
        const config = view && view.plugin_config ? view.plugin_config : null;
        const value = config ? config[key] : undefined;
        return value === undefined || value === null || value === ''
          ? (fallback || '')
          : String(value);
      }

      function localModelLine() {
        if (!localModel) return '';
        const parts = [];
        if (localModel.installed) {
          parts.push(t('backendLocalInstalled', {
            path: localModel.path || '—',
            dim: String(localModel.dim || ''),
            license: localModel.license || '—',
          }));
        } else {
          const missing = Array.isArray(localModel.missing) ? localModel.missing : [];
          parts.push(t('backendLocalMissing', { missing: missing.length ? missing.join(', ') : '—' }));
        }
        if (localModel.active_source) {
          parts.push(t('backendLocalSourceActive', { source: localModel.active_source }));
        }
        const bases = (Array.isArray(localModel.sources) ? localModel.sources : [])
          .map(function (item) { return item && item.base; })
          .filter(Boolean);
        if (bases.length) parts.push(t('backendLocalSourceBases', { bases: bases.join(' , ') }));
        return parts.join(' · ');
      }

      /** 下载源下拉：auto + 清单里的镜像（由 sidecar 报回）+ 自定义。 */
      function sourceOptions() {
        const options = [{ value: 'auto', label: t('backendLocalSourceAuto') }];
        const available = localModel && Array.isArray(localModel.available_sources)
          ? localModel.available_sources
          : [
            { source_id: 'huggingface', label: 'Hugging Face' },
            { source_id: 'modelscope', label: '魔搭 ModelScope' },
          ];
        available.forEach(function (item) {
          options.push({ value: String(item.source_id), label: String(item.label || item.source_id) });
        });
        options.push({ value: 'custom', label: t('backendLocalSourceCustom') });
        return options.map(function (option) {
          return h('option', { key: option.value, value: option.value }, option.label);
        });
      }

      /** 草稿里的下载源变了就重探一次，状态行上的候选地址才不会过期。 */
      function refreshLocalModel() {
        const query = { action: 'local_model' };
        if (draft.local_embedding_source) query.source = draft.local_embedding_source;
        if (draft.local_embedding_source_url) query.source_url = draft.local_embedding_source_url;
        apiGet(query)
          .then(function (data) {
            setLocalModel(data && data.local_model ? data.local_model : null);
          })
          .catch(function () {});
      }

      function modelPicker(target) {
        const list = modelLists[target] || EMPTY_MODEL_LIST;
        const hasEndpoint = Boolean(targetEndpoint(target));
        const models = Array.isArray(list.models) ? list.models : [];
        const modelKey = target + '_model';
        const current = String(draft[modelKey] || '');
        const options = [h('option', { key: '__none', value: '' }, t('backendModelsPlaceholder'))].concat(
          models.map(function (id) { return h('option', { key: id, value: id }, id); }),
        );
        return h('div', { style: S.stack },
          h('div', { style: S.toolbar },
            h('button', {
              type: 'button',
              style: buttonStyle(false, list.loading || !hasEndpoint),
              disabled: list.loading || !hasEndpoint,
              onClick: function () { loadModels(target); },
            }, list.loading ? t('backendModelsFetching') : t('backendModelsFetch')),
            models.length
              ? h('select', {
                value: models.indexOf(current) >= 0 ? current : '',
                'aria-label': t('backendModelsSelectLabel'),
                onChange: function (event) {
                  if (event.target.value) update(modelKey, event.target.value);
                },
                style: S.select,
              }, options)
              : null,
            !hasEndpoint ? h('span', { style: S.secondary }, t('backendModelsNeedEndpoint')) : null,
          ),
          list.note ? h('span', { style: S.secondary }, list.note) : null,
          list.error ? h(Banner, { kind: 'error' }, list.error) : null,
        );
      }

      function modeLine() {
        if (!view) return '';
        if (view.mode === 'endpoint') {
          return t('backendModeEndpoint', { endpoint: view.side_llm.endpoint || '—' });
        }
        if (view.mode === 'dsh') {
          const model = view.dsh_model || {};
          return t('backendModeDsh', {
            provider: model.provider || '—',
            model: model.model || '—',
          });
        }
        return view.dsh_available ? t('backendModeHeuristic') : t('backendModeDshUnavailable');
      }

      if (loading) {
        return h('div', { style: S.empty }, t('loading'));
      }
      if (loadError) {
        return h(Banner, { kind: 'error' }, loadError);
      }

      return h('div', { style: S.stack },
        h('p', { style: S.paragraph }, t('backendExplainer')),
        h('div', { style: S.card },
          h('h3', { style: S.subheading }, t('backendDepsHeading')),
          h('span', { style: S.secondary }, t('backendDepsExplain')),
          h('div', { style: S.toolbar },
            h('button', {
              type: 'button',
              style: buttonStyle(false, depsBusy),
              disabled: depsBusy,
              onClick: installPythonDeps,
            }, depsBusy ? t('backendDepsInstalling') : t('backendDepsInstall')),
            h('span', { style: S.secondary }, depsLine()),
          ),
          depsNote ? h(Banner, { kind: 'info' }, depsNote) : null,
          depsError ? h(Banner, { kind: 'error' }, depsError) : null,
        ),
        h(Banner, { kind: view && view.mode === 'heuristic' ? 'warn' : 'info' }, modeLine()),
        h('div', { style: S.card },
          h('h3', { style: S.subheading }, t('backendExtractionHeading')),
          field('side_llm_endpoint', t('backendEndpointLabel'), t('backendEndpointPlaceholder'), {
            hint: t('backendEndpointHint'),
          }),
          field('side_llm_model', t('backendModelLabel'), t('backendModelPlaceholder')),
          modelPicker('side_llm'),
          field('side_llm_api_key', t('backendApiKeyLabel'), view && view.side_llm && view.side_llm.api_key_set
            ? t('backendApiKeySet')
            : '', { type: 'password' }),
          h('span', { style: S.secondary }, pluginValue('side_llm_endpoint')
            ? t('backendPluginConfig', { value: pluginValue('side_llm_endpoint') })
            : t('backendPluginConfigEmpty')),
        ),
        h('div', { style: S.card },
          h('h3', { style: S.subheading }, t('backendEmbeddingHeading')),
          field('embedding_endpoint', t('backendEndpointLabel'), t('backendEndpointPlaceholder'), {
            hint: t('backendEndpointHint'),
          }),
          field('embedding_model', t('backendModelLabel'), 'text-embedding-3-small'),
          modelPicker('embedding'),
          field('embedding_dim', t('backendDimensionLabel'), String(
            (view && view.embedding && view.embedding.dim) || 1024,
          ), { inputMode: 'numeric', hint: t('backendDimensionHint') }),
          field('embedding_api_key', t('backendApiKeyLabel'), view && view.embedding && view.embedding.api_key_set
            ? t('backendApiKeySet')
            : '', { type: 'password' }),
          h('span', { style: S.secondary }, pluginValue('embedding_endpoint')
            ? t('backendPluginConfig', { value: pluginValue('embedding_endpoint') })
            : t('backendPluginConfigEmpty')),
          h('div', { style: S.stack },
            h('span', { style: S.label }, t('backendLocalHeading')),
            h('span', { style: S.secondary }, t('backendLocalExplain')),
            h('label', { style: S.stack },
              h('span', { style: S.label }, t('backendLocalSourceLabel')),
              h('select', {
                value: draft.local_embedding_source || 'auto',
                'aria-label': t('backendLocalSourceLabel'),
                onChange: function (event) {
                  update('local_embedding_source', event.target.value);
                  refreshLocalModel();
                },
                style: S.select,
              }, sourceOptions()),
              draft.local_embedding_source === 'custom'
                ? h('input', {
                  style: S.input,
                  type: 'text',
                  value: draft.local_embedding_source_url || '',
                  placeholder: 'https://modelscope.cn/models/BAAI/bge-small-zh-v1.5/resolve/master/',
                  'aria-label': t('backendLocalSourceUrlLabel'),
                  onChange: function (event) {
                    update('local_embedding_source_url', event.target.value);
                  },
                  onBlur: refreshLocalModel,
                })
                : null,
              draft.local_embedding_source === 'custom'
                ? h('span', { style: S.secondary }, t('backendLocalSourceUrlHint'))
                : null,
              draft.local_embedding_source === 'auto' && draft.local_embedding_source_url
                ? h('span', { style: S.secondary }, t('backendLocalSourceUrlInactive'))
                : null,
            ),
            h('div', { style: S.toolbar },
              h('button', {
                type: 'button',
                style: buttonStyle(false, localBusy),
                disabled: localBusy,
                onClick: downloadLocalModel,
              }, localBusy ? t('backendLocalDownloading') : t('backendLocalDownload')),
              h('span', { style: S.secondary }, localModelLine()),
            ),
            view && view.local_embedding && view.local_embedding.active
              ? h('span', { style: S.secondary },
                t('backendLocalActive', { kind: view.local_embedding.active })
                  + (view.local_embedding.detail
                    ? t('backendLocalActiveWhy', { detail: view.local_embedding.detail })
                    : ''))
              : null,
            localModel && localModel.source_error
              ? h(Banner, { kind: 'error' }, t('backendLocalSourceError', { message: localModel.source_error }))
              : null,
            localNote ? h(Banner, { kind: 'info' }, localNote) : null,
            localError ? h(Banner, { kind: 'error' }, localError) : null,
          ),
        ),
        h('p', { style: S.secondary }, t('backendClearHint')),
        saveError ? h(Banner, { kind: 'error' }, saveError) : null,
        note ? h(Banner, { kind: 'info' }, note) : null,
        reembedArmed ? h(Banner, { kind: 'warn' }, t('backendReembedConfirmHint')) : null,
        reembedNote ? h(Banner, { kind: 'info' }, reembedNote) : null,
        h('div', { style: S.toolbar },
          h('button', {
            type: 'button',
            style: S.primaryButton,
            disabled: saving,
            onClick: save,
          }, saving ? t('backendSaving') : t('backendSave')),
          h('button', {
            type: 'button',
            style: buttonStyle(false, reembedding || saving),
            disabled: reembedding || saving,
            onClick: reembed,
          }, reembedding
            ? t('backendReembedding')
            : (reembedArmed ? t('backendReembedConfirm') : t('backendReembed'))),
        ),
      );
    }

    function MemorySection(props) {
      const t = props.t;
      const locale = props.locale;
      const subscribe = React.useCallback(function (callback) {
        return locale.subscribe(callback);
      }, [locale]);
      const getSnapshot = React.useCallback(function () {
        return locale.getSnapshot();
      }, [locale]);
      React.useSyncExternalStore(subscribe, getSnapshot, getSnapshot);

      const [activeTab, setActiveTab] = React.useState('profile');
      const [health, setHealth] = React.useState(null);
      const [healthError, setHealthError] = React.useState('');
      const [healthLoading, setHealthLoading] = React.useState(true);

      React.useEffect(function () {
        let alive = true;
        setHealthLoading(true);
        apiGet({ action: 'health' })
          .then(function (data) {
            if (!alive) return;
            setHealth(data);
            setHealthError('');
          })
          .catch(function (error) {
            if (!alive) return;
            setHealth(null);
            setHealthError(errorMessage(error));
          })
          .finally(function () {
            if (alive) setHealthLoading(false);
          });
        return function () { alive = false; };
      }, []);

      const backend = health && health.backend ? health.backend : null;
      const backendDown = Boolean(healthError) || Boolean(backend && backend.available === false);
      const disabled = backendDown;
      const config = health && health.config ? health.config : null;
      const graphMaxNodes = toPositiveInt(config && config.graph_max_nodes, 200);
      const importMaxMB = toPositiveInt(config && config.import_max_file_size_mb, 2048);
      const scope = health && health.scope ? health.scope : null;
      const scopeValue = scope
        ? [scope.tenant_id, scope.user_id].filter(function (value) {
          return value !== undefined && value !== null && value !== '';
        }).join(' / ') || '—'
        : healthLoading
          ? t('scopeLoading')
          : t('scopeUnavailable');
      const detail = backend && typeof backend.detail === 'string' && backend.detail
        ? backend.detail
        : t('backendDetailFallback');
      const problem = backend && backend.problem ? backend.problem : null;
      const problemText = problem
        ? t('backendMissingDeps', {
          packages: Array.isArray(problem.packages) ? problem.packages.join(', ') : '',
          command: problem.command,
        })
        : '';

      const tabs = [
        { id: 'profile', label: t('tabProfile') },
        { id: 'memories', label: t('tabMemories') },
        { id: 'graph', label: t('tabGraph') },
        { id: 'backup', label: t('tabBackup') },
        { id: 'backend', label: t('tabBackend') },
      ];

      let content = null;
      if (activeTab === 'profile') {
        content = h(ProfileTab, { t: t, disabled: disabled });
      } else if (activeTab === 'memories') {
        content = h(ManageTab, {
          t: t,
          disabled: disabled,
          onOpenGraph: function () { setActiveTab('graph'); },
        });
      } else if (activeTab === 'graph') {
        content = h(GraphTab, { t: t, disabled: disabled, maxNodes: graphMaxNodes });
      } else if (activeTab === 'backup') {
        content = h(BackupTab, {
          t: t,
          disabled: disabled,
          config: config,
          importMaxMB: importMaxMB,
        });
      } else {
        // Backend settings stay editable while the backend is down: that is
        // exactly when a user needs to fix the model endpoints.
        content = h(BackendTab, { t: t });
      }

      return h('div', { style: S.page },
        h('div', { style: S.header },
          h('div', { style: S.headerRow },
            h('h2', { style: S.title }, t('title')),
            h('span', { style: S.scope }, t('scopeLabel') + ': ' + scopeValue),
          ),
          healthError
            ? h(Banner, { kind: 'error' }, t('healthError', { message: healthError }))
            : backendDown
              ? h(Banner, { kind: 'warn' }, problemText || (t('backendUnavailable') + ' ' + detail))
              : null,
        ),
        h('div', { role: 'tablist', 'aria-label': t('tabsLabel'), style: S.tabs },
          tabs.map(function (tab) {
            const selected = activeTab === tab.id;
            return h('button', {
              key: tab.id,
              type: 'button',
              role: 'tab',
              id: 'atom-memory-tab-' + tab.id,
              'aria-selected': selected,
              'aria-controls': selected ? 'atom-memory-panel-' + tab.id : undefined,
              style: tabButtonStyle(selected),
              onClick: function () { setActiveTab(tab.id); },
            }, tab.label);
          }),
        ),
        h('div', {
          role: 'tabpanel',
          id: 'atom-memory-panel-' + activeTab,
          'aria-labelledby': 'atom-memory-tab-' + activeTab,
          style: S.panel,
        }, content),
      );
    }

    return {
      inject: ['slots', 'locale'],
      apply(ctx) {
        const t = ctx.locale.bind('atomMemory');

        ctx.effect(function () {
          const disposers = [
            ctx.locale.register('atomMemory', 'en', EN_DICT),
            ctx.locale.register('atomMemory', 'zh', ZH_DICT),
          ];
          return function () {
            disposers.forEach(function (dispose) {
              try {
                dispose();
              } catch (error) {
                console.error('atom-memory: locale disposer failed', error);
              }
            });
          };
        }, 'atom-memory: locales');

        const Section = function AtomMemorySection() {
          return h(MemorySection, { t: t, locale: ctx.locale });
        };

        ctx.slots.inject('settings.section', function () {
          return ctx.slots.register({
            name: 'settings.section',
            id: 'atom-memory',
            order: 16,
            label: function () { return t('nav'); },
          }, Section);
        });

        const Notice = function AtomMemoryHealthNotice() {
          return h(HealthNotice, { t: t, locale: ctx.locale });
        };

        ctx.slots.inject('conversation.input.dock', function () {
          return ctx.slots.register({
            name: 'conversation.input.dock',
            id: 'atom-memory-health',
            order: 40,
          }, Notice);
        });
      },
    };
  },
});
