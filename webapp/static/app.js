const BUILT_IN_ATLAS_PRESETS = {
  schaefer200_17networks: {
    preset: "schaefer200_17networks",
    name: "Schaefer200_17Networks",
    expected_nodes: 200,
    labels_file: "resources/atlas/Schaefer200_17Networks/Schaefer200_17Networks_labels.tsv",
    coordinates_file: "resources/atlas/Schaefer200_17Networks/Schaefer200_17Networks_coordinates.csv",
    coordinates_format: "csv",
    validation_coordinates_file: "",
    brainnet_surface_file: "",
    atlas_image_file: "resources/atlas/Schaefer200_17Networks/Schaefer2018_200Parcels_17Networks_order_FSLMNI152_1mm.nii",
    matrix_atlas_image_file: "resources/atlas/Schaefer200_17Networks/Schaefer2018_200Parcels_17Networks_order_FSLMNI152_3mm.nii",
    manifest_file: "resources/atlas/Schaefer200_17Networks/Schaefer200_17Networks_atlas_manifest.json",
    require_matrix_node_order: true,
  },
  schaefer400_17networks: {
    preset: "schaefer400_17networks",
    name: "Schaefer400_17Networks",
    expected_nodes: 400,
    labels_file: "resources/atlas/Schaefer400_17Networks/Schaefer400_17Networks_labels.tsv",
    coordinates_file: "resources/atlas/Schaefer400_17Networks/Schaefer400_17Networks_coordinates.csv",
    coordinates_format: "csv",
    validation_coordinates_file: "",
    brainnet_surface_file: "",
    atlas_image_file: "resources/atlas/Schaefer400_17Networks/Schaefer2018_400Parcels_17Networks_order_FSLMNI152_1mm.nii",
    matrix_atlas_image_file: "resources/atlas/Schaefer400_17Networks/Schaefer2018_400Parcels_17Networks_order_FSLMNI152_3mm.nii",
    manifest_file: "resources/atlas/Schaefer400_17Networks/Schaefer400_17Networks_atlas_manifest.json",
    require_matrix_node_order: true,
  },
};

const state = {
  config: null,
  configPath: "",
  dirty: true,
  qcReady: false,
  logCount: 0,
  logLines: [],
  steps: [],
  stepStates: {},
  polling: null,
  atlasPresets: {...BUILT_IN_ATLAS_PRESETS},
};

const $ = (id) => document.getElementById(id);
const text = (id) => $(id).value.trim();
const numberValue = (id) => Number($(id).value);
const listValue = (id) => text(id).split(",").map(x => x.trim()).filter(Boolean);
const setValue = (id, value) => { $(id).value = value ?? ""; };
const setChecked = (id, value) => {
  const element = $(id);
  if (element) element.checked = Boolean(value);
};
const checkedValue = (id, fallback = false) => {
  const element = $(id);
  return element ? Boolean(element.checked) : Boolean(fallback);
};
const get = (obj, path, fallback = "") => path.split(".").reduce((o, k) => o?.[k], obj) ?? fallback;

function showToast(message, error = false) {
  const toast = $("toast");
  toast.textContent = message;
  toast.className = `toast show${error ? " error" : ""}`;
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => toast.className = "toast", 3600);
}

async function api(url, options = {}) {
  const response = await fetch(url, {
    headers: {"Content-Type": "application/json"},
    ...options,
  });
  const data = await response.json();
  if (!response.ok || data.ok === false) throw new Error(data.error || "请求失败");
  return data;
}

function updateCovariateEmptyState() {
  const container = $("covariate-rows");
  const old = container.querySelector(".covariate-empty");
  if (old) old.remove();
  if (!container.querySelector(".covariate-row")) {
    const empty = document.createElement("div");
    empty.className = "covariate-empty";
    empty.textContent = "当前不纳入协变量；点击“添加协变量”逐行填写。";
    container.appendChild(empty);
  }
}

function updateCovariateRow(row) {
  const categorical = row.querySelector(".covariate-type").value === "categorical";
  const reference = row.querySelector(".reference-level");
  reference.disabled = !categorical;
  reference.required = categorical;
  reference.placeholder = categorical ? "例如 F 或 Center1" : "连续变量不需要";
  if (!categorical) reference.value = "";
}

function addCovariateRow(name = "", type = "continuous", reference = "") {
  const container = $("covariate-rows");
  container.querySelector(".covariate-empty")?.remove();
  const row = document.createElement("div");
  row.className = "covariate-row";
  row.innerHTML = `
    <input class="covariate-name" type="text" list="metadata-column-options" placeholder="participants.csv列名" value="${escapeHtml(name)}">
    <select class="covariate-type"><option value="continuous">连续变量</option><option value="categorical">分类变量</option></select>
    <input class="reference-level" type="text" placeholder="仅分类变量填写" value="${escapeHtml(reference)}">
    <button class="remove-covariate" type="button" title="删除该协变量">删除</button>`;
  row.querySelector(".covariate-type").value = type;
  row.querySelector(".covariate-type").addEventListener("change", () => updateCovariateRow(row));
  row.querySelector(".remove-covariate").addEventListener("click", () => {
    row.remove();
    updateCovariateEmptyState();
    markDirty();
  });
  container.appendChild(row);
  updateCovariateRow(row);
}

function populateCovariateRows(config) {
  const container = $("covariate-rows");
  container.innerHTML = "";
  const references = get(config, "statistics.categorical_reference_levels", {});
  get(config, "statistics.continuous_covariates", []).forEach(name => {
    addCovariateRow(String(name), "continuous", "");
  });
  get(config, "statistics.categorical_covariates", []).forEach(name => {
    addCovariateRow(String(name), "categorical", String(references[name] ?? ""));
  });
  updateCovariateEmptyState();
}

function collectCovariates() {
  const continuous = [];
  const categorical = [];
  const references = {};
  const seen = new Set();
  document.querySelectorAll(".covariate-row").forEach(row => {
    const name = row.querySelector(".covariate-name").value.trim();
    if (!name) return;
    if (seen.has(name)) throw new Error(`协变量重复：${name}`);
    seen.add(name);
    const type = row.querySelector(".covariate-type").value;
    if (type === "continuous") {
      continuous.push(name);
    } else {
      categorical.push(name);
      const reference = row.querySelector(".reference-level").value.trim();
      if (!reference) throw new Error(`请填写分类协变量 ${name} 的参照水平`);
      references[name] = reference;
    }
  });
  return {continuous, categorical, references};
}

function applyAtlasPreset(preset, mark = true) {
  const custom = preset === "custom";
  const settings = state.atlasPresets?.[preset] || BUILT_IN_ATLAS_PRESETS[preset];
  if (settings && !custom) {
    setValue("atlas-name", settings.name);
    setValue("expected-nodes", settings.expected_nodes);
    setValue("labels-file", settings.labels_file);
    setValue("coordinates-file", settings.coordinates_file);
    setValue("coordinates-format", settings.coordinates_format);
    setValue("validation-coordinates", settings.validation_coordinates_file || "");
    setValue("brainnet-surface-file", settings.brainnet_surface_file || "");
    setValue("atlas-image-file", settings.atlas_image_file || "");
    if (mark || !text("matrix-atlas-image-file")) {
      setValue("matrix-atlas-image-file", settings.matrix_atlas_image_file || "");
    }
    if (mark || !text("atlas-manifest-file")) {
      setValue("atlas-manifest-file", settings.manifest_file || "");
    }
    setChecked("require-matrix-node-order", settings.require_matrix_node_order !== false);
    if (mark) setValue("matrix-node-order-file", "");
  }
  for (const id of ["atlas-name", "expected-nodes", "labels-file", "coordinates-file", "coordinates-format"]) {
    $(id).readOnly = !custom && $(id).tagName === "INPUT";
    $(id).disabled = !custom && $(id).tagName === "SELECT";
  }
  if (mark) markDirty();
}

function populateForm(config) {
  state.config = structuredClone(config);
  setValue("data-dir", get(config, "project.data_dir"));
  setValue("output-dir", get(config, "project.output_dir"));
  setValue("metadata-file", get(config, "metadata.file"));
  setValue("subject-column", get(config, "metadata.subject_column"));
  setValue("group-column", get(config, "metadata.group_column"));
  setValue("symmetry-tolerance", get(config, "quality_control.symmetry_tolerance", 1e-10));
  setValue("minimum-group-size", get(config, "quality_control.minimum_subjects_per_group", 2));
  setChecked("exact-subject-match", get(config, "quality_control.require_exact_subject_match", true));
  for (const name of ["r", "z"]) {
    setValue(`${name}-directory`, get(config, `matrices.${name}.directory`));
    setValue(`${name}-pattern`, get(config, `matrices.${name}.file_pattern`));
    setValue(`${name}-regex`, get(config, `matrices.${name}.subject_id_regex`));
    setValue(`${name}-format`, get(config, `matrices.${name}.format`, "text"));
    setValue(`${name}-delimiter`, get(config, `matrices.${name}.delimiter`, "whitespace"));
  }
  setValue("reference-name", get(config, "reference.name", "pooled_reference"));
  setValue("reference-matrix-set", get(config, "reference.matrix_set", "z"));
  setValue("reference-averaging", get(config, "reference.averaging", "fisher_z"));
  setValue("reference-selection", get(config, "reference.selection", "all"));
  setValue("reference-groups", get(config, "reference.groups", []).join(","));
  setValue("approach", get(config, "gradient.approach", "dm"));
  setValue("kernel", get(config, "gradient.kernel", "normalized_angle"));
  setValue("sparsity", get(config, "gradient.sparsity", .9));
  setValue("negative-policy", get(config, "gradient.negative_policy", "keep"));
  setValue("n-components", get(config, "gradient.n_components", 10));
  setValue("component-selection-mode", "fixed_qc");
  setValue("summary-components", "1,2,3");
  setValue("alpha", get(config, "gradient.alpha", .5));
  setValue("diffusion-time", get(config, "gradient.diffusion_time", 0));
  setValue("gradient-seed", get(config, "gradient.random_state", 0));
  setValue("alignment", get(config, "individual_gradients.alignment", "procrustes"));
  setValue("individual-matrix-set", get(config, "individual_gradients.matrix_set", "r"));
  setValue("alignment-warning", get(config, "individual_gradients.minimum_alignment_correlation", get(config, "individual_gradients.correlation_warning_threshold", .3)));
  setValue("sensitivity-sparsities", get(config, "gradient.sensitivity_sparsities", [.9,.8,.7]).join(","));
  setValue("minimum-subspace-similarity", get(config, "gradient.minimum_subspace_similarity", .8));
  const analysisComponents = get(config, "statistics.analysis_components", [1, 2]);
  for (const component of [1, 2, 3]) {
    setChecked(`analysis-g${component}`, analysisComponents.map(Number).includes(component));
  }
  setChecked("global-dispersion", get(config, "statistics.include_global_dispersion", false));
  populateCovariateRows(config);
  setValue("global-correction-method", get(config, "statistics.global_correction_method", "fdr_bh"));
  setValue("n-permutations", get(config, "statistics.permutation.n_permutations", 10000));
  setValue("permutation-seed", get(config, "statistics.permutation.random_state", 0));
  setValue("exchangeability-blocks", get(config, "statistics.permutation.exchangeability_blocks", []).join(","));
  setChecked("run-permutation-sensitivity", get(config, "statistics.permutation.run_sensitivity", false));
  setValue("stat-alpha", get(config, "statistics.alpha", .05));
  setValue("node-analysis-mode", get(config, "node_statistics.analysis_mode", "both"));
  setValue("atlas-preset", get(config, "atlas.preset", "schaefer200_17networks"));
  setValue("atlas-name", get(config, "atlas.name", "Schaefer200_17Networks"));
  setValue("expected-nodes", get(config, "atlas.expected_nodes", 200));
  setValue("labels-file", get(config, "atlas.labels_file"));
  setValue("coordinates-file", get(config, "atlas.coordinates_file"));
  setValue("coordinates-format", get(config, "atlas.coordinates_format", "brainnet_node"));
  setValue("validation-coordinates", get(config, "atlas.validation_coordinates_file"));
  setValue("brainnet-surface-file", get(config, "atlas.brainnet_surface_file"));
  setValue("atlas-image-file", get(config, "atlas.atlas_image_file"));
  setValue("matrix-atlas-image-file", get(config, "atlas.matrix_atlas_image_file"));
  setValue("matrix-node-order-file", get(config, "atlas.matrix_node_order_file"));
  setValue("atlas-manifest-file", get(config, "atlas.manifest_file"));
  setChecked("require-matrix-node-order", get(config, "atlas.require_matrix_node_order", true));
  setValue("coordinate-tolerance", get(config, "atlas.coordinate_tolerance_mm", 5));
  setValue("figure-dpi", get(config, "figures.dpi", 600));
  setChecked("chinese-paper-package", get(config, "reporting.create_chinese_paper_package", true));
  setChecked("chinese-thesis-figures", get(config, "reporting.create_chinese_thesis_figure_package", false));
  applyAtlasPreset(text("atlas-preset"), false);
  updateReferenceGroups(get(config, "statistics.reference_group") ? [get(config, "statistics.reference_group")] : []);
  markDirty();
}

function collectConfig() {
  const config = structuredClone(state.config);
  config.project.data_dir = text("data-dir");
  config.project.output_dir = text("output-dir");
  config.metadata.file = text("metadata-file");
  config.metadata.subject_column = text("subject-column");
  config.metadata.group_column = text("group-column");
  for (const [name, scale] of [["r", "correlation"], ["z", "fisher_z"]]) {
    config.matrices[name] = config.matrices[name] || {};
    Object.assign(config.matrices[name], {
      directory: text(`${name}-directory`), file_pattern: text(`${name}-pattern`),
      subject_id_regex: text(`${name}-regex`), format: text(`${name}-format`),
      delimiter: text(`${name}-delimiter`), value_scale: scale,
    });
  }
  const referenceMatrixSet = text("reference-matrix-set");
  const individualMatrixSet = text("individual-matrix-set");
  Object.assign(config.quality_control, {
    matrix_sets: [...new Set([referenceMatrixSet, individualMatrixSet])],
    matrix_set: individualMatrixSet, minimum_groups: 2, output_subdir: "01_quality_control",
    minimum_subjects_per_group: numberValue("minimum-group-size"),
    symmetry_tolerance: numberValue("symmetry-tolerance"),
    require_exact_subject_match: checkedValue("exact-subject-match", true),
  });
  Object.assign(config.reference, {
    matrix_set: referenceMatrixSet, name: text("reference-name"), selection: text("reference-selection"),
    groups: listValue("reference-groups"), averaging: text("reference-averaging"),
  });
  Object.assign(config.gradient, {
    approach: text("approach"), kernel: text("kernel"), sparsity: numberValue("sparsity"),
    negative_policy: text("negative-policy"), n_components: numberValue("n-components"),
    alpha: numberValue("alpha"), diffusion_time: numberValue("diffusion-time"),
    random_state: numberValue("gradient-seed"),
    sensitivity_sparsities: listValue("sensitivity-sparsities").map(Number),
    minimum_subspace_similarity: numberValue("minimum-subspace-similarity"),
  });
  Object.assign(config.individual_gradients, {
    matrix_set: individualMatrixSet, alignment: text("alignment"),
    minimum_alignment_correlation: numberValue("alignment-warning"),
  });
  config.summary.selection_mode = "fixed_qc";
  config.summary.components = [1, 2, 3];
  const savedAnalysisComponents = get(config, "statistics.analysis_components", [1, 2]).map(Number);
  const analysisComponents = [1, 2, 3].filter(component =>
    checkedValue(`analysis-g${component}`, savedAnalysisComponents.includes(component))
  );
  if (!analysisComponents.length) {
    throw new Error("请至少勾选一个统计梯度：G1、G2或G3");
  }
  const covariates = collectCovariates();
  Object.assign(config.statistics, {
    analysis_components: analysisComponents,
    component_metrics: ["range"],
    include_global_dispersion: checkedValue(
      "global-dispersion",
      get(config, "statistics.include_global_dispersion", false),
    ),
    continuous_covariates: covariates.continuous,
    categorical_covariates: covariates.categorical,
    reference_group: text("reference-group"), alpha: numberValue("stat-alpha"),
    global_correction_method: text("global-correction-method"),
    categorical_reference_levels: covariates.references,
  });
  config.statistics.permutation = config.statistics.permutation || {};
  Object.assign(config.statistics.permutation, {
    n_permutations: numberValue("n-permutations"), random_state: numberValue("permutation-seed"),
    exchangeability_blocks: listValue("exchangeability-blocks"),
    run_sensitivity: checkedValue(
      "run-permutation-sensitivity",
      get(config, "statistics.permutation.run_sensitivity", false),
    ),
  });
  Object.assign(config.node_statistics, {
    run_pairwise: true,
    analysis_mode: text("node-analysis-mode"),
    primary_outcome: text("node-analysis-mode") === "nodal_eccentricity" ? "nodal_eccentricity" : "regional_gradient_scores",
    raw_gradient_coordinate_tests: text("node-analysis-mode") !== "nodal_eccentricity",
    gradient_score_fdr_scope: "per_component",
    posthoc_gate: "omnibus_fdr",
    posthoc_correction: "holm",
  });
  Object.assign(config.atlas, {
    preset: text("atlas-preset"), name: text("atlas-name"), labels_file: text("labels-file"),
    coordinates_file: text("coordinates-file"), coordinates_format: text("coordinates-format"),
    validation_coordinates_file: text("validation-coordinates"),
    brainnet_surface_file: text("brainnet-surface-file"),
    atlas_image_file: text("atlas-image-file"),
    matrix_atlas_image_file: text("matrix-atlas-image-file"),
    matrix_node_order_file: text("matrix-node-order-file"),
    manifest_file: text("atlas-manifest-file"),
    require_matrix_node_order: checkedValue("require-matrix-node-order", true),
    coordinate_tolerance_mm: numberValue("coordinate-tolerance"),
    expected_nodes: numberValue("expected-nodes"),
    enable_network_analysis: [
      "schaefer200_17networks",
      "schaefer400_17networks",
    ].includes(text("atlas-preset")),
  });
  config.figures = {dpi: numberValue("figure-dpi")};
  config.reporting = config.reporting || {};
  Object.assign(config.reporting, {
    language: "en",
    filename_language: "zh_CN",
    create_chinese_paper_package: checkedValue(
      "chinese-paper-package",
      get(config, "reporting.create_chinese_paper_package", true),
    ),
    preserve_english_outputs: true,
    publication_theme: "nature",
  });
  return config;
}

function markDirty() {
  state.dirty = true;
  state.qcReady = false;
  updateStepButtons();
  setStatus("idle", "设置待质控");
}

function setStatus(kind, label) {
  const el = $("global-status");
  el.className = `status-pill ${kind}`;
  el.innerHTML = `<span></span>${label}`;
}

function updateStepButtons(job = {}) {
  const running = Boolean(job.running);
  document.querySelectorAll(".step-run").forEach(button => {
    const code = button.dataset.step;
    if (code === "01") {
      button.disabled = running;
      return;
    }
    const previous = String(Number(code) - 1).padStart(2, "0");
    const prerequisiteReady = Boolean(state.stepStates?.[previous]?.completed);
    button.disabled = running || state.dirty || !state.qcReady || !prerequisiteReady;
  });
}

function renderGradientSelection(report) {
  const box = $("gradient-selection-result");
  if (!report || !report.selected_components?.length) {
    box.className = "inspection empty";
    box.textContent = "G1-G3已预先锁定；第3、4步完成后显示质量门禁结果。";
    return;
  }
  const selected = report.selected_components.map(value => `G${value}`).join("、");
  const warnings = report.warnings || [];
  box.className = "inspection";
  const referenceQc = report.reference_qc || {};
  const sensitivity = referenceQc.sparsity_sensitivity || [];
  box.innerHTML = `<strong>预设统计维度：</strong>${escapeHtml(selected)}。
    <div>${escapeHtml(report.decision || "")}</div>
    <div>参考梯度质控：${escapeHtml(referenceQc.status || "等待第3步")}；未使用组别、P值或组间效应选择维度。</div>
    ${sensitivity.length ? `<div>稀疏度稳定性：${sensitivity.map(row => `${Number(row.sparsity).toFixed(2)}→${Number(row.mean_subspace_similarity).toFixed(3)}`).join("；")}</div>` : ""}
    ${warnings.length ? `<ul class="warning-list">${warnings.map(value => `<li>${escapeHtml(value)}</li>`).join("")}</ul>` : ""}`;
}

function updateReferenceGroups(groups, selected = "") {
  const select = $("reference-group");
  const current = selected || select.value || get(state.config || {}, "statistics.reference_group", "");
  select.innerHTML = "";
  groups.forEach(group => {
    const option = document.createElement("option");
    option.value = group; option.textContent = group;
    select.appendChild(option);
  });
  if ([...select.options].some(o => o.value === current)) select.value = current;
}

function renderInspection(result) {
  const groups = (result.group_order || Object.keys(result.group_counts)).map(name => [name, result.group_counts[name]]);
  updateReferenceGroups(groups.map(([name]) => name));
  $("metadata-column-options").innerHTML = (result.metadata_columns || [])
    .map(name => `<option value="${escapeHtml(name)}"></option>`).join("");
  $("inspection-result").className = "inspection";
  $("inspection-result").innerHTML = `
    <strong>预检查完成：</strong>被试表 ${result.n_subjects_in_metadata} 人，自动识别 ${result.n_groups} 组，
    将生成 ${result.n_pairwise_contrasts} 个两两比较。
    <div class="group-summary">${groups.map(([g,n]) => `<span class="group-chip">${escapeHtml(g)} · n=${n}</span>`).join("")}</div>
    <div class="group-summary">${result.matrix_sets.map(m => `<span class="group-chip">${escapeHtml(m.name)}矩阵 · ${m.file_count}个文件${m.exists ? "" : " · 目录不存在"}</span>`).join("")}</div>`;
}

function escapeHtml(value) {
  return String(value).replace(/[&<>'"]/g, char => ({"&":"&amp;","<":"&lt;",">":"&gt;","'":"&#39;",'"':"&quot;"}[char]));
}

function renderQc(report) {
  if (!report) return;
  const passed = report.status === "passed";
  const groups = report.groups || {};
  const design = report.statistical_design || {};
  const matrices = report.matrix_sets || [];
  const warnings = report.warnings || [];
  const errors = report.errors || [];
  $("qc-result").className = `qc-report ${passed ? "passed" : "failed"}`;
  $("qc-result").innerHTML = `
    <h3>${passed ? "✓ 强制性质控通过" : "✕ 质控未通过"}</h3>
    <p>${escapeHtml(report.message || "")}</p>
    ${passed ? `<div class="qc-metrics">
      <div class="qc-metric"><strong>${report.subjects?.n_subjects ?? "–"}</strong><span>被试</span></div>
      <div class="qc-metric"><strong>${groups.n_groups ?? "–"}</strong><span>组别</span></div>
      <div class="qc-metric"><strong>${groups.n_pairwise_contrasts ?? "–"}</strong><span>两两比较</span></div>
      <div class="qc-metric"><strong>${design.residual_degrees_of_freedom ?? "–"}</strong><span>残差自由度</span></div>
    </div>
    <div class="group-summary">${matrices.map(m => `<span class="group-chip">${escapeHtml(m.matrix_set)} · ${m.n_subjects}×${m.n_nodes}×${m.n_nodes} · ${m.positive_support_check_applies ? `置零后支持不足行 ${m.rows_below_target_positive_support}` : "第3步检查affinity连通性"}</span>`).join("")}</div>` : ""}
    ${(warnings.length || errors.length) ? `<ul class="warning-list">${[...errors, ...warnings].map(x => `<li>${escapeHtml(x)}</li>`).join("")}</ul>` : ""}`;
  state.qcReady = passed;
  state.dirty = !passed;
  updateStepButtons();
  setStatus(passed ? "passed" : "failed", passed ? "质控已通过" : "质控未通过");
}

function renderStepper(job = {}) {
  if (job.step_states) state.stepStates = job.step_states;
  const completed = new Set(
    Object.entries(state.stepStates || {})
      .filter(([, value]) => value.completed)
      .map(([code]) => code)
  );
  $("stepper").innerHTML = state.steps.map(step => {
    let cls = "";
    if (completed.has(step.code)) cls = "done";
    if (job.current_step === step.code) cls = "active";
    if (job.status === "failed" && (job.failed_step || job.current_step) === step.code) cls = "failed";
    return `<div class="step-item ${cls}"><strong>${step.code}</strong><span>${escapeHtml(step.label)}</span></div>`;
  }).join("");
}

async function inspectData() {
  try {
    const result = await api("/api/inspect", {method: "POST", body: JSON.stringify({config: collectConfig(), config_path: text("config-path")})});
    renderInspection(result); showToast("数据结构预检查完成");
  } catch (error) { showToast(error.message, true); }
}

async function runStep(code) {
  try {
    const payload = {step: code, config_path: text("config-path")};
    if (code === "08") {
      payload.generate_chinese_thesis_figures = checkedValue(
        "chinese-thesis-figures", false
      );
    }
    if (code === "01") {
      payload.config = collectConfig();
    } else if (state.dirty || !state.qcReady) {
      throw new Error("设置已变化，请重新运行第01步质控");
    }
    const result = await api("/api/run-step", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    if (code === "01") state.config = payload.config;
    state.configPath = result.config_path;
    setValue("config-path", result.config_path);
    state.logCount = 0;
    state.logLines = [];
    $("log-output").textContent = "";
    if (code === "03") renderGradientSelection(null);
    setStatus("running", `正在运行第${code}步`);
    updateStepButtons({running: true});
    startPolling();
    showToast(`第${code}步已启动；本次只运行这一项`);
  } catch (error) {
    showToast(error.message, true);
  }
}

async function pollStatus() {
  try {
    const job = await api(`/api/status?log_from=${state.logCount}`);
    if (job.logs?.length) {
      state.logLines.push(...job.logs); state.logCount = job.log_count;
      const log = $("log-output"); log.textContent = state.logLines.join("\n"); log.scrollTop = log.scrollHeight;
    }
    renderStepper(job);
    if (job.gradient_selection) renderGradientSelection(job.gradient_selection);
    $("cancel-run").disabled = !job.running;
    updateStepButtons(job);
    if (job.running) {
      setStatus("running", `正在运行第${job.current_step || "…"}步`);
    }
    if (!job.running && ["completed", "failed", "cancelled"].includes(job.status)) {
      clearInterval(state.polling); state.polling = null;
      if (job.qc_report) renderQc(job.qc_report);
      if (job.status === "completed") {
        const completedCode = String(job.kind || "").replace("step_", "");
        const completedLabel = completedCode === "01" ? "质控已通过" : `第${completedCode}步已完成`;
        setStatus("completed", completedLabel);
        showToast(completedCode === "01"
          ? "第01步质控通过，第02步已解锁"
          : `第${completedCode}步完成；仅解锁紧接的下一步`);
      } else {
        setStatus("failed", job.status === "cancelled" ? "运行已取消" : "运行失败");
        showToast(job.error || "运行未完成", true);
      }
      updateStepButtons(job);
    }
  } catch (error) { console.error(error); }
}

function startPolling() {
  if (state.polling) clearInterval(state.polling);
  pollStatus(); state.polling = setInterval(pollStatus, 850);
}

async function browse(button) {
  if (button.dataset.busy === "true") return;
  const originalLabel = button.textContent;
  button.dataset.busy = "true";
  button.disabled = true;
  button.textContent = "正在打开…";
  showToast("正在打开Windows本地选择窗口，请稍候");
  try {
    const target = $(button.dataset.target);
    const result = await api("/api/choose-path", {method: "POST", body: JSON.stringify({kind: button.dataset.browse, initial: target.value, title: "选择本地路径"})});
    if (result.path) { target.value = result.path; target.dispatchEvent(new Event("input", {bubbles: true})); }
  } catch (error) {
    showToast(error.message, true);
  } finally {
    button.dataset.busy = "false";
    button.disabled = false;
    button.textContent = originalLabel;
  }
}

async function loadExistingConfig() {
  try {
    const pick = await api("/api/choose-path", {method: "POST", body: JSON.stringify({kind: "file", initial: text("config-path"), title: "选择TOML配置"})});
    if (!pick.path) return;
    const result = await api("/api/load-config", {method: "POST", body: JSON.stringify({path: pick.path})});
    state.atlasPresets = {...BUILT_IN_ATLAS_PRESETS, ...(result.atlas_presets || {})};
    state.configPath = result.source_path;
    state.stepStates = result.step_states || {};
    setValue("config-path", result.source_path);
    populateForm(result.config);
    renderGradientSelection(result.gradient_selection);
    renderStepper({step_states: state.stepStates});
    if (result.qc_valid && result.qc_report) {
      updateReferenceGroups(result.qc_report.groups?.group_order || [], get(result.config, "statistics.reference_group", ""));
      renderQc(result.qc_report);
    }
    showToast(result.qc_valid ? "配置及有效质控已载入" : "配置已载入，请预检查并重新质控");
  } catch (error) { showToast(error.message, true); }
}

async function initialize() {
  try {
    const result = await api("/api/config");
    state.atlasPresets = {...BUILT_IN_ATLAS_PRESETS, ...(result.atlas_presets || {})};
    state.steps = result.steps;
    state.stepStates = result.step_states || {};
    state.configPath = result.suggested_save_path;
    setValue("config-path", result.suggested_save_path);
    populateForm(result.config);
    renderGradientSelection(result.gradient_selection);
    renderStepper({step_states: state.stepStates});
    if (result.qc_valid && result.qc_report) {
      updateReferenceGroups(result.qc_report.groups?.group_order || [], get(result.config, "statistics.reference_group", ""));
      renderQc(result.qc_report);
    }
  } catch (error) { showToast(error.message, true); }
}

document.addEventListener("input", event => {
  const runtimeOnly = new Set(["chinese-thesis-figures"]);
  if (event.target.closest("input,select") && event.target.id !== "config-path" && !runtimeOnly.has(event.target.id)) markDirty();
});
$("add-covariate").addEventListener("click", () => { addCovariateRow(); markDirty(); });
$("atlas-preset").addEventListener("change", () => applyAtlasPreset(text("atlas-preset")));
document.querySelectorAll("[data-browse]").forEach(button => button.addEventListener("click", () => browse(button)));
$("inspect-data").addEventListener("click", inspectData);
document.querySelectorAll(".step-run").forEach(button => {
  button.addEventListener("click", () => runStep(button.dataset.step));
});
$("load-config").addEventListener("click", loadExistingConfig);
$("cancel-run").addEventListener("click", async () => { await api("/api/cancel", {method: "POST", body: "{}"}); });
$("open-output").addEventListener("click", async () => {
  try { await api("/api/open-output", {method: "POST", body: JSON.stringify({config_path: text("config-path")})}); }
  catch (error) { showToast(error.message, true); }
});
$("copy-log").addEventListener("click", async () => { await navigator.clipboard.writeText(state.logLines.join("\n")); showToast("日志已复制"); });

initialize();
