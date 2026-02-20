import React, { useEffect, useMemo, useState } from "react";
import {
  fetchHealth,
  fetchResolverSettings,
  ingestDocument,
  runQuery,
  runResolverTune,
  saveResolverSettings
} from "./api";

const initialIngest = {
  file: null,
  sourceId: "",
  sourceTitle: "",
  sourceUrl: "",
  sourceAuthor: "",
  sourceDate: "",
  sourceDocType: "",
  sourceAuthority: "",
  authorityMethod: "manual",
  mode: "dedup"
};

const initialQuery = {
  question: "",
  topK: 5,
  mode: "full",
  compareEnabled: false,
  compareModeA: "full",
  compareModeB: "rag_baseline"
};

const initialResolverForm = {
  wYear: 0.34,
  wDocType: 0.33,
  wAuthority: 0.33,
  delta: 0.1
};

const initialTuneForm = {
  datasetFile: null,
  seed: 42,
  devRatio: 0.3,
  step: 0.05,
  deltaMin: 0.0,
  deltaMax: 0.3,
  deltaStep: 0.05
};

const ui = {
  ru: {
    language: "Язык",
    refreshHealth: "Обновить статус",
    refreshing: "Обновление...",
    backend: "Бэкенд",
    vectorstore: "Векторное хранилище",
    llm: "LLM",
    indexedDocs: "Документов в индексе",
    offline: "офлайн",
    unknown: "неизвестно",
    na: "н/д",
    llmNoData: "Нет данных health",
    llmReady: (provider) => `LLM готов (${provider})`,
    llmFallback: "LLM fallback включен",

    eyebrow: "RAG Панель",
    heroTitle: "Панель анализа противоречий",
    heroLead:
      "Загружай источники, задавай вопрос и смотри извлеченные утверждения и конфликты.",

    ingestTitle: "Загрузка документа",
    ingestSubtitle: "Загрузи файл и заполни метаданные источника",
    file: "Файл",
    sourceId: "Source ID",
    sourceTitle: "Название источника",
    sourceUrl: "Ссылка на источник",
    author: "Автор",
    date: "Дата",
    datePlaceholder: "01.02.2025",
    dateHint: "Пример: 01.02.2025 или 2025-02-01",
    docType: "Тип документа",
    authority: "Authority [0..1]",
    authorityMethod: "Метод authority",
    ingestMode: "Режим индексации",
    modeAppend: "append (добавить)",
    modeDedup: "dedup (без дублей)",
    modeReplace: "replace (переиндексировать)",
    ingest: "Загрузить",
    uploading: "Загрузка...",
    chooseFile: "Сначала выбери файл",
    requiredSourceFields: "source_id и source_title обязательны",
    ingestFailed: "Ошибка загрузки",
    indexedChunkText: "Проиндексировано чанков",
    totalDocs: "Всего документов",

    askTitle: "Запрос к бэкенду",
    askSubtitle: "Запусти поиск и анализ противоречий",
    question: "Вопрос",
    topK: "Top K",
    runMode: "Режим",
    compareMode: "Compare mode",
    compareModeA: "Режим A",
    compareModeB: "Режим B",
    modeFull: "full (полная система)",
    modeRagBaseline: "rag_baseline (без конфликт-слоя)",
    modeYearOnly: "year_only (только year)",
    modeDocTypeOnly: "doc_type_only (только doc_type)",
    modeNoAuthority: "no_authority (без authority)",
    runQuery: "Выполнить запрос",
    runCompare: "Сравнить режимы",
    analyzing: "Анализ...",
    questionRequired: "Нужно ввести вопрос",
    queryFailed: "Ошибка запроса",

    answer: "Ответ",
    resolution: "Сводка",
    noSummary: "Нет сводки",
    confidence: "Уверенность",
    conflicts: "Конфликты",
    dominant: "Доминирующий источник",
    claims: "Утверждения",
    contradictions: "Противоречия",
    noContradictions: "Противоречия не найдены",
    unknownSource: "неизвестный источник",
    score: "оценка",
    method: "метод",
    provider: "провайдер",
    model: "модель",
    fallbackReason: "причина fallback",
    pairsTotal: "пар всего",
    pairsCompared: "сравнено",
    pairsSkipped: "отсечено prefilter",
    docsLlm: "документов через LLM",
    docsHeuristic: "документов эвристикой",
    rawJson: "Сырой JSON",

    resolverSettingsTitle: "Resolver Settings",
    resolverSettingsSubtitle: "Настройка весов year/doc_type/authority и порога δ",
    resolverSource: "Источник настроек",
    resolverVersion: "Версия весов",
    resolverUpdatedAt: "Обновлено",
    resolverLastTune: "Последний тюнинг",
    resolverDelta: "Порог δ",
    saveSettings: "Сохранить настройки",
    savingSettings: "Сохранение...",
    settingsSaved: "Настройки сохранены",
    settingsError: "Ошибка сохранения настроек",
    weightsHint: "Сумма весов должна быть равна 1.0",
    tunedWarning: "Используются дефолтные веса. Рекомендуется выполнить tuning на dev-наборе.",

    tuneTitle: "Tune Weights",
    tuneSubtitle: "Grid-search tuning по размеченному dataset",
    tuneDataset: "Dataset JSON",
    tuneRun: "Запустить tuning",
    tuneRunning: "Тюнинг...",
    tuneError: "Ошибка tuning",
    tuneResult: "Результат tuning",
    tuneBest: "Лучшие параметры",
    tuneDev: "Метрики DEV",
    tuneTest: "Метрики TEST",

    conflictResolution: "Конфликт-резолвер",
    decision: "Решение",
    delta: "δ",
    reasons: "Причины",
    uncertainties: "Неопределенности",
    scoresBySource: "Scores по источникам",
    year: "Год",
    docTypeCol: "Тип",
    authorityCol: "Authority",
    scoreTotal: "Итоговый score",
    source: "Источник",
    compareResults: "Сравнение режимов",
    conflictsPresence: "Конфликты",
    yes: "да",
    no: "нет",
    explanation: "Объяснение",
    losingSources: "Проигравшие источники",
    components: "Компоненты",
    resolverSnapshot: "Снимок resolver",
    datasetVersion: "Версия датасета",
    weightsVersionShort: "Версия весов",
    unknownDecision: "нет решения",
    disabled: "отключено"
  },
  en: {
    language: "Language",
    refreshHealth: "Refresh Health",
    refreshing: "Refreshing...",
    backend: "Backend",
    vectorstore: "Vectorstore",
    llm: "LLM",
    indexedDocs: "Indexed docs",
    offline: "offline",
    unknown: "unknown",
    na: "n/a",
    llmNoData: "No health data",
    llmReady: (provider) => `LLM ready (${provider})`,
    llmFallback: "LLM fallback active",

    eyebrow: "RAG Workbench",
    heroTitle: "Contradiction Intelligence Panel",
    heroLead:
      "Upload evidence, ask questions, and inspect extracted claims and conflicts.",

    ingestTitle: "Ingest Document",
    ingestSubtitle: "Upload a file and attach source metadata",
    file: "File",
    sourceId: "Source ID",
    sourceTitle: "Source title",
    sourceUrl: "Source URL",
    author: "Author",
    date: "Date",
    datePlaceholder: "2025-02-01",
    dateHint: "Example: 2025-02-01 or 01.02.2025",
    docType: "Document type",
    authority: "Authority [0..1]",
    authorityMethod: "Authority method",
    ingestMode: "Index mode",
    modeAppend: "append",
    modeDedup: "dedup",
    modeReplace: "replace",
    ingest: "Ingest",
    uploading: "Uploading...",
    chooseFile: "Choose a file first",
    requiredSourceFields: "source_id and source_title are required",
    ingestFailed: "Ingest failed",
    indexedChunkText: "Indexed chunks",
    totalDocs: "Total docs",

    askTitle: "Ask Backend",
    askSubtitle: "Run retrieval and contradiction analysis",
    question: "Question",
    topK: "Top K",
    runMode: "Mode",
    compareMode: "Compare mode",
    compareModeA: "Mode A",
    compareModeB: "Mode B",
    modeFull: "full",
    modeRagBaseline: "rag_baseline (no conflict layer)",
    modeYearOnly: "year_only (year only)",
    modeDocTypeOnly: "doc_type_only (doc_type only)",
    modeNoAuthority: "no_authority (authority disabled)",
    runQuery: "Run Query",
    runCompare: "Compare Modes",
    analyzing: "Analyzing...",
    questionRequired: "Question is required",
    queryFailed: "Query failed",

    answer: "Answer",
    resolution: "Resolution",
    noSummary: "No summary",
    confidence: "Confidence",
    conflicts: "Conflicts",
    dominant: "Dominant",
    claims: "Claims",
    contradictions: "Contradictions",
    noContradictions: "No contradictions found",
    unknownSource: "unknown source",
    score: "score",
    method: "method",
    provider: "provider",
    model: "model",
    fallbackReason: "fallback reason",
    pairsTotal: "pairs total",
    pairsCompared: "compared",
    pairsSkipped: "prefilter skipped",
    docsLlm: "docs via LLM",
    docsHeuristic: "docs via heuristic",
    rawJson: "Raw JSON",

    resolverSettingsTitle: "Resolver Settings",
    resolverSettingsSubtitle: "Configure year/doc_type/authority weights and delta",
    resolverSource: "Weights source",
    resolverVersion: "Weights version",
    resolverUpdatedAt: "Updated at",
    resolverLastTune: "Last tune",
    resolverDelta: "Delta",
    saveSettings: "Save settings",
    savingSettings: "Saving...",
    settingsSaved: "Settings saved",
    settingsError: "Failed to save settings",
    weightsHint: "Weights must sum to 1.0",
    tunedWarning: "Default weights are active. Run tuning on labeled dev dataset.",

    tuneTitle: "Tune Weights",
    tuneSubtitle: "Grid-search tuning over labeled dataset",
    tuneDataset: "Dataset JSON",
    tuneRun: "Run tuning",
    tuneRunning: "Tuning...",
    tuneError: "Tuning failed",
    tuneResult: "Tuning result",
    tuneBest: "Best params",
    tuneDev: "DEV metrics",
    tuneTest: "TEST metrics",

    conflictResolution: "Conflict Resolution",
    decision: "Decision",
    delta: "Delta",
    reasons: "Reasons",
    uncertainties: "Uncertainties",
    scoresBySource: "Scores by source",
    year: "Year",
    docTypeCol: "Type",
    authorityCol: "Authority",
    scoreTotal: "Score",
    source: "Source",
    compareResults: "Mode Comparison",
    conflictsPresence: "Conflicts",
    yes: "yes",
    no: "no",
    explanation: "Explanation",
    losingSources: "Losing sources",
    components: "Components",
    resolverSnapshot: "Resolver snapshot",
    datasetVersion: "Dataset version",
    weightsVersionShort: "Weights version",
    unknownDecision: "no decision",
    disabled: "disabled"
  }
};

function Badge({ tone = "default", className = "", children }) {
  return <span className={`badge badge-${tone} ${className}`.trim()}>{children}</span>;
}

function SectionTitle({ title, subtitle }) {
  return (
    <div className="section-head">
      <h2>{title}</h2>
      {subtitle ? <p>{subtitle}</p> : null}
    </div>
  );
}

function normalizeDateInput(rawDate) {
  const value = String(rawDate || "").trim();
  if (!value) {
    return "";
  }

  const ruMatch = value.match(/^(\d{2})\.(\d{2})\.(\d{4})$/);
  if (ruMatch) {
    const [, dd, mm, yyyy] = ruMatch;
    return `${yyyy}-${mm}-${dd}`;
  }

  return value;
}

function cleanAnswerText(text) {
  return String(text || "").replace(/\*\*/g, "").trim();
}

function normalizeWeight(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric) || numeric < 0) {
    return 0;
  }
  return Number(numeric.toFixed(4));
}

function formatDateTime(value) {
  if (!value) return "-";
  return String(value).replace("T", " ").replace("Z", " UTC");
}

function modeLabel(mode, t) {
  if (mode === "full") return t.modeFull;
  if (mode === "rag_baseline") return t.modeRagBaseline;
  if (mode === "year_only") return t.modeYearOnly;
  if (mode === "doc_type_only") return t.modeDocTypeOnly;
  if (mode === "no_authority") return t.modeNoAuthority;
  return mode || t.na;
}

function extractConflictResolution(result) {
  return result?.conflict_resolution || result?.resolution?.conflict_resolution || {};
}

function extractScoreRows(result) {
  return extractConflictResolution(result)?.scores_by_source || [];
}

function extractSourceNames(result) {
  const names = (result?.sources || [])
    .map((item) => item.source_title || item.source_id)
    .filter(Boolean);
  return Array.from(new Set(names));
}

function extractDatasetVersion(result) {
  if (!result) return "";
  const direct = result?.meta?.dataset_version || result?.meta?.dataset;
  if (direct) return String(direct);
  const datasets = (result?.sources || [])
    .map((item) => item.dataset)
    .filter(Boolean);
  return Array.from(new Set(datasets)).join(", ");
}

function extractWeightsVersion(result) {
  const raw =
    result?.tuning_info?.weights_version ||
    extractConflictResolution(result)?.weights_version ||
    result?.resolver_settings_effective?.weights_version ||
    "";
  const text = String(raw || "");
  const prefixes = ["full:", "rag_baseline:", "year_only:", "doc_type_only:", "no_authority:"];
  const hit = prefixes.find((prefix) => text.startsWith(prefix));
  if (hit) {
    return text.slice(hit.length);
  }
  return text;
}

function conflictsCount(result) {
  if (!result) return 0;
  if (Number.isFinite(result?.resolution?.conflict_count)) {
    return Number(result.resolution.conflict_count);
  }
  return Array.isArray(result?.contradictions) ? result.contradictions.length : 0;
}

function losingSources(result) {
  const rows = extractScoreRows(result);
  if (!rows.length) return [];
  const decision = String(extractConflictResolution(result)?.decision || "").toLowerCase();
  if (decision === "both") return [];
  const sorted = [...rows].sort((a, b) => Number(b.score || 0) - Number(a.score || 0));
  return sorted.slice(1).map((item) => item.source_title || item.source_id).filter(Boolean);
}

function componentFlags(result) {
  if (!result || typeof result.components_enabled !== "object") return [];
  return Object.entries(result.components_enabled).map(
    ([name, enabled]) => `${name}:${enabled ? "on" : "off"}`
  );
}

export default function App() {
  const [language, setLanguage] = useState("ru");
  const t = ui[language];

  const [health, setHealth] = useState(null);
  const [healthLoading, setHealthLoading] = useState(false);
  const [healthError, setHealthError] = useState("");

  const [ingestForm, setIngestForm] = useState(initialIngest);
  const [ingestLoading, setIngestLoading] = useState(false);
  const [ingestResult, setIngestResult] = useState(null);
  const [ingestError, setIngestError] = useState("");

  const [queryForm, setQueryForm] = useState(initialQuery);
  const [queryLoading, setQueryLoading] = useState(false);
  const [queryResult, setQueryResult] = useState(null);
  const [compareResult, setCompareResult] = useState(null);
  const [queryError, setQueryError] = useState("");

  const [resolverSettings, setResolverSettings] = useState(null);
  const [resolverForm, setResolverForm] = useState(initialResolverForm);
  const [resolverLoading, setResolverLoading] = useState(false);
  const [resolverError, setResolverError] = useState("");
  const [resolverInfo, setResolverInfo] = useState("");

  const [tuneForm, setTuneForm] = useState(initialTuneForm);
  const [tuneLoading, setTuneLoading] = useState(false);
  const [tuneError, setTuneError] = useState("");
  const [tuneResult, setTuneResult] = useState(null);
  const [activeTab, setActiveTab] = useState("status");

  async function loadHealth() {
    setHealthLoading(true);
    setHealthError("");
    try {
      const result = await fetchHealth();
      setHealth(result);
    } catch (error) {
      setHealthError(error.message || "Failed to fetch health");
    } finally {
      setHealthLoading(false);
    }
  }

  async function loadResolverSettings() {
    setResolverLoading(true);
    setResolverError("");
    try {
      const result = await fetchResolverSettings();
      setResolverSettings(result);
      setResolverForm({
        wYear: normalizeWeight(result.weights?.w_year ?? 0.34),
        wDocType: normalizeWeight(result.weights?.w_doc_type ?? 0.33),
        wAuthority: normalizeWeight(result.weights?.w_authority ?? 0.33),
        delta: normalizeWeight(result.delta ?? 0.1)
      });
    } catch (error) {
      setResolverError(error.message || t.settingsError);
    } finally {
      setResolverLoading(false);
    }
  }

  useEffect(() => {
    loadHealth();
    loadResolverSettings();
  }, []);

  useEffect(() => {
    setQueryForm((prev) => {
      if (activeTab === "compare" && !prev.compareEnabled) {
        return { ...prev, compareEnabled: true };
      }
      if (activeTab === "query" && prev.compareEnabled) {
        return { ...prev, compareEnabled: false };
      }
      return prev;
    });
  }, [activeTab]);

  async function onIngestSubmit(event) {
    event.preventDefault();
    setIngestError("");
    setIngestResult(null);

    if (!ingestForm.file) {
      setIngestError(t.chooseFile);
      return;
    }
    if (!ingestForm.sourceId.trim() || !ingestForm.sourceTitle.trim()) {
      setIngestError(t.requiredSourceFields);
      return;
    }

    setIngestLoading(true);
    try {
      const result = await ingestDocument({
        ...ingestForm,
        sourceDate: normalizeDateInput(ingestForm.sourceDate)
      });
      setIngestResult(result);
      setIngestForm((prev) => ({ ...prev, file: null }));
      await loadHealth();
    } catch (error) {
      setIngestError(error.message || t.ingestFailed);
    } finally {
      setIngestLoading(false);
      const fileInput = document.getElementById("ingest-file");
      if (fileInput) {
        fileInput.value = "";
      }
    }
  }

  async function onQuerySubmit(event) {
    event.preventDefault();
    setQueryError("");
    setQueryResult(null);
    setCompareResult(null);

    if (!queryForm.question.trim()) {
      setQueryError(t.questionRequired);
      return;
    }

    setQueryLoading(true);
    try {
      if (queryForm.compareEnabled) {
        const [left, right] = await Promise.all([
          runQuery({
            question: queryForm.question,
            topK: queryForm.topK,
            mode: queryForm.compareModeA,
            language
          }),
          runQuery({
            question: queryForm.question,
            topK: queryForm.topK,
            mode: queryForm.compareModeB,
            language
          })
        ]);
        setCompareResult({
          leftMode: queryForm.compareModeA,
          rightMode: queryForm.compareModeB,
          left,
          right
        });
      } else {
        const result = await runQuery({ ...queryForm, language });
        setQueryResult(result);
      }
      await loadHealth();
    } catch (error) {
      setQueryError(error.message || t.queryFailed);
    } finally {
      setQueryLoading(false);
    }
  }

  async function onResolverSave(event) {
    event.preventDefault();
    setResolverError("");
    setResolverInfo("");

    const payload = {
      wYear: normalizeWeight(resolverForm.wYear),
      wDocType: normalizeWeight(resolverForm.wDocType),
      wAuthority: normalizeWeight(resolverForm.wAuthority),
      delta: normalizeWeight(resolverForm.delta)
    };
    const sum = Number((payload.wYear + payload.wDocType + payload.wAuthority).toFixed(6));
    if (Math.abs(sum - 1) > 0.0001) {
      setResolverError(`${t.weightsHint}. current=${sum}`);
      return;
    }

    setResolverLoading(true);
    try {
      const result = await saveResolverSettings(payload);
      setResolverSettings(result);
      setResolverInfo(t.settingsSaved);
      await loadHealth();
    } catch (error) {
      setResolverError(error.message || t.settingsError);
    } finally {
      setResolverLoading(false);
    }
  }

  async function onTuneSubmit(event) {
    event.preventDefault();
    setTuneError("");
    setTuneResult(null);

    if (!tuneForm.datasetFile) {
      setTuneError(t.chooseFile);
      return;
    }

    setTuneLoading(true);
    try {
      const result = await runResolverTune({
        datasetFile: tuneForm.datasetFile,
        seed: Number(tuneForm.seed || 42),
        devRatio: Number(tuneForm.devRatio || 0.3),
        step: Number(tuneForm.step || 0.05),
        deltaMin: Number(tuneForm.deltaMin || 0.0),
        deltaMax: Number(tuneForm.deltaMax || 0.3),
        deltaStep: Number(tuneForm.deltaStep || 0.05)
      });
      setTuneResult(result);
      await loadResolverSettings();
      await loadHealth();
    } catch (error) {
      setTuneError(error.message || t.tuneError);
    } finally {
      setTuneLoading(false);
      const input = document.getElementById("tune-dataset-file");
      if (input) input.value = "";
    }
  }

  const contradictions = queryResult?.contradictions || [];
  const claims = queryResult?.claims || [];
  const claimsMeta = queryResult?.meta?.claims || {};
  const nliMeta = queryResult?.meta?.nli || {};
  const answerMeta = queryResult?.meta?.answer || {};
  const conflictResolution =
    queryResult?.conflict_resolution || queryResult?.resolution?.conflict_resolution || {};
  const scoreRows = conflictResolution?.scores_by_source || [];
  const compareLeft = compareResult?.left || null;
  const compareRight = compareResult?.right || null;
  const compareDatasetVersion = Array.from(
    new Set([extractDatasetVersion(compareLeft), extractDatasetVersion(compareRight)].filter(Boolean))
  ).join(", ");
  const compareWeightsVersion = Array.from(
    new Set([extractWeightsVersion(compareLeft), extractWeightsVersion(compareRight)].filter(Boolean))
  ).join(" | ");
  const compareResolverSnapshot = {
    weights:
      resolverSettings?.weights ||
      compareLeft?.resolver_settings_effective?.weights ||
      compareRight?.resolver_settings_effective?.weights ||
      {},
    delta:
      resolverSettings?.delta ??
      compareLeft?.resolver_settings_effective?.delta ??
      compareRight?.resolver_settings_effective?.delta ??
      null,
    weights_source:
      resolverSettings?.weights_source ||
      compareLeft?.resolver_settings_effective?.weights_source ||
      compareRight?.resolver_settings_effective?.weights_source ||
      "",
    weights_version:
      resolverSettings?.weights_version ||
      compareLeft?.resolver_settings_effective?.weights_version ||
      compareRight?.resolver_settings_effective?.weights_version ||
      "",
  };
  const weightsSum = Number(
    (
      Number(resolverForm.wYear || 0) +
      Number(resolverForm.wDocType || 0) +
      Number(resolverForm.wAuthority || 0)
    ).toFixed(4)
  );
  const tabs = [
    { id: "status", label: language === "ru" ? "Status" : "Status" },
    { id: "sources", label: language === "ru" ? "Sources" : "Sources" },
    { id: "ingest", label: language === "ru" ? "Ingest" : "Ingest" },
    { id: "query", label: language === "ru" ? "Query" : "Query" },
    { id: "compare", label: language === "ru" ? "Compare" : "Compare" },
    { id: "resolver", label: language === "ru" ? "Resolver" : "Resolver" },
    { id: "evaluation", label: language === "ru" ? "Evaluation" : "Evaluation" }
  ];
  const hasLeftPanel = activeTab === "ingest" || activeTab === "resolver";
  const hasRightPanel =
    activeTab === "query" || activeTab === "compare" || activeTab === "evaluation";

  const sourceRows = useMemo(() => {
    const rows = new Map();

    function upsertSource(item = {}) {
      const sourceId = String(item.source_id || item.sourceId || "").trim();
      if (!sourceId) return;

      const sourceTitle = item.source_title || item.sourceTitle || sourceId;
      const sourceYear =
        item.source_year ??
        item.year ??
        (String(item.source_date || item.sourceDate || "").slice(0, 4) || "");
      const docType =
        item.doc_type || item.source_doc_type || item.sourceDocType || item.type || "";
      const authorityRaw = item.authority ?? item.source_authority ?? item.sourceAuthority;
      const authorityMethod =
        item.authority_method || item.source_authority_method || item.method || "";
      const authorityValue = Number(authorityRaw);
      const chunks = Number(item.chunks || item.chunk_count || 0);

      const current = rows.get(sourceId) || {
        sourceId,
        title: sourceTitle,
        year: "",
        docType: "",
        authority: "",
        authorityMethod: "",
        chunks: 0
      };

      rows.set(sourceId, {
        sourceId,
        title: sourceTitle || current.title,
        year: sourceYear || current.year,
        docType: docType || current.docType,
        authority: Number.isFinite(authorityValue) ? authorityValue : current.authority,
        authorityMethod: authorityMethod || current.authorityMethod,
        chunks: Number.isFinite(chunks) && chunks > 0 ? chunks : current.chunks
      });
    }

    (queryResult?.sources || []).forEach(upsertSource);
    (queryResult?.claims || []).forEach(upsertSource);
    (extractScoreRows(queryResult) || []).forEach(upsertSource);

    return Array.from(rows.values()).sort((a, b) => a.sourceId.localeCompare(b.sourceId));
  }, [queryResult]);

  const sourceAuthorityValues = sourceRows
    .map((row) => Number(row.authority))
    .filter((value) => Number.isFinite(value));
  const sourceYears = sourceRows
    .map((row) => Number(row.year))
    .filter((value) => Number.isFinite(value) && value >= 1900);
  const avgAuthority = sourceAuthorityValues.length
    ? (
        sourceAuthorityValues.reduce((sum, value) => sum + value, 0) /
        sourceAuthorityValues.length
      ).toFixed(2)
    : t.na;
  const newestYear = sourceYears.length ? String(Math.max(...sourceYears)) : t.na;

  const statusRows = [
    {
      component: t.backend,
      ok: !healthError && String(health?.status || "").toLowerCase() !== "down",
      provider: health?.status || t.unknown,
      lastError: healthError || "—"
    },
    {
      component: t.vectorstore,
      ok: Boolean(health?.vector_backend),
      provider: health?.vector_backend || t.na,
      lastError: "—"
    },
    {
      component: "LLM (claims)",
      ok: Boolean(health?.llm?.claims_enabled),
      provider: `${health?.llm?.claims_provider || t.na} ${health?.llm?.claims_model || ""}`.trim(),
      lastError: health?.llm?.claims_enabled ? "—" : t.offline
    },
    {
      component: "LLM (nli)",
      ok: Boolean(health?.llm?.nli_enabled),
      provider: `${health?.llm?.nli_provider || t.na} ${health?.llm?.nli_model || ""}`.trim(),
      lastError: health?.llm?.nli_enabled ? "—" : t.offline
    },
    {
      component: "LLM (answer)",
      ok: Boolean(health?.llm?.answer_enabled),
      provider: `${health?.llm?.answer_provider || t.na} ${health?.llm?.answer_model || ""}`.trim(),
      lastError: health?.llm?.answer_enabled ? "—" : t.offline
    }
  ];

  return (
    <div className="app-shell">
      <header className="top-header">
        <div className="brand-block">
          <div className="brand-mark">CAR</div>
          <div>
            <h1 className="brand-title">Conflict-Aware RAG</h1>
            <p className="brand-subtitle">
              {language === "ru"
                ? "Research Prototype — Explainable Conflict Resolution"
                : "Research Prototype — Explainable Conflict Resolution"}
            </p>
          </div>
        </div>

        <div className="top-actions">
          <div className="lang-switch" role="group" aria-label={t.language}>
            <span>{t.language}</span>
            <button
              className={`lang-btn ${language === "ru" ? "active" : ""}`}
              onClick={() => setLanguage("ru")}
              type="button"
            >
              RU
            </button>
            <button
              className={`lang-btn ${language === "en" ? "active" : ""}`}
              onClick={() => setLanguage("en")}
              type="button"
            >
              EN
            </button>
          </div>

          <button
            className="button ghost"
            onClick={() => {
              loadHealth();
              loadResolverSettings();
            }}
            disabled={healthLoading || resolverLoading}
          >
            {healthLoading ? t.refreshing : t.refreshHealth}
          </button>
        </div>
      </header>

      <nav className="top-tabs" aria-label="Main sections">
        {tabs.map((tab) => (
          <button
            key={tab.id}
            type="button"
            className={`tab-btn ${activeTab === tab.id ? "active" : ""}`}
            onClick={() => setActiveTab(tab.id)}
          >
            {tab.label}
          </button>
        ))}
      </nav>

      {healthError ? <p className="error-banner">{healthError}</p> : null}

      {activeTab === "status" ? (
        <section className="tab-page">
          <div className="page-head">
            <div>
              <h2>{language === "ru" ? "System Status Dashboard" : "System Status Dashboard"}</h2>
              <p>
                {language === "ru"
                  ? "Состояние компонентов, конфигурация resolver и диагностика деградации"
                  : "Component health, resolver configuration, and degradation diagnostics"}
              </p>
            </div>
            <button
              type="button"
              className="button ghost"
              onClick={() => {
                loadHealth();
                loadResolverSettings();
              }}
              disabled={healthLoading || resolverLoading}
            >
              {healthLoading ? t.refreshing : language === "ru" ? "Refresh" : "Refresh"}
            </button>
          </div>

          <article className="panel">
            <div className="status-row">
              <h3>{language === "ru" ? "Overall Status" : "Overall Status"}</h3>
              <Badge tone={healthError ? "danger" : "success"}>
                {healthError ? t.offline : health?.status || t.unknown}
              </Badge>
            </div>
          </article>

          <article className="panel">
            <h3>{language === "ru" ? "Component Status" : "Component Status"}</h3>
            <div className="table-wrap">
              <table className="score-table">
                <thead>
                  <tr>
                    <th>{language === "ru" ? "Component" : "Component"}</th>
                    <th>{language === "ru" ? "Status" : "Status"}</th>
                    <th>{language === "ru" ? "Provider/Backend" : "Provider/Backend"}</th>
                    <th>{language === "ru" ? "Last Error" : "Last Error"}</th>
                  </tr>
                </thead>
                <tbody>
                  {statusRows.map((row) => (
                    <tr key={row.component}>
                      <td>{row.component}</td>
                      <td>
                        <Badge tone={row.ok ? "success" : "warn"}>{row.ok ? "OK" : "WARN"}</Badge>
                      </td>
                      <td>{row.provider || t.na}</td>
                      <td>{row.lastError}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </article>

          <article className="panel">
            <h3>{language === "ru" ? "Resolver Configuration" : "Resolver Configuration"}</h3>
            <div className="stats-grid">
              <div className="stat-card">
                <span>{t.resolverSource}</span>
                <strong>{resolverSettings?.weights_source || t.na}</strong>
              </div>
              <div className="stat-card">
                <span>{t.resolverVersion}</span>
                <strong>{resolverSettings?.weights_version || t.na}</strong>
              </div>
              <div className="stat-card">
                <span>{t.resolverDelta}</span>
                <strong>{resolverSettings?.delta ?? t.na}</strong>
              </div>
              <div className="stat-card">
                <span>{t.resolverLastTune}</span>
                <strong>{formatDateTime(resolverSettings?.last_tune_at)}</strong>
              </div>
            </div>
          </article>
        </section>
      ) : null}

      {activeTab === "sources" ? (
        <section className="tab-page">
          <div className="page-head">
            <div>
              <h2>{language === "ru" ? "Sources Management" : "Sources Management"}</h2>
              <p>
                {language === "ru"
                  ? "Управление метаданными источников и показателями authority"
                  : "Manage document corpus metadata and authority scores"}
              </p>
            </div>
            <button
              type="button"
              className="button ghost"
              onClick={loadHealth}
              disabled={healthLoading}
            >
              {language === "ru" ? "Reindex All" : "Reindex All"}
            </button>
          </div>

          <article className="panel note-banner">
            <p>
              <strong>Note:</strong>{" "}
              {language === "ru"
                ? "изменения источников влияют на качество ответа, разрешение конфликтов и метрики."
                : "deleting or changing sources affects answer quality and resolver metrics."}
            </p>
          </article>

          <div className="stats-grid four">
            <article className="stat-card">
              <span>{language === "ru" ? "Total Sources" : "Total Sources"}</span>
              <strong>{sourceRows.length}</strong>
            </article>
            <article className="stat-card">
              <span>{language === "ru" ? "Total Chunks" : "Total Chunks"}</span>
              <strong>{health?.indexed_docs ?? 0}</strong>
            </article>
            <article className="stat-card">
              <span>{language === "ru" ? "Avg Authority" : "Avg Authority"}</span>
              <strong>{avgAuthority}</strong>
            </article>
            <article className="stat-card">
              <span>{language === "ru" ? "Newest Year" : "Newest Year"}</span>
              <strong>{newestYear}</strong>
            </article>
          </div>

          <article className="panel">
            <h3>{language === "ru" ? "All Sources" : "All Sources"} ({sourceRows.length})</h3>
            <div className="table-wrap">
              <table className="score-table">
                <thead>
                  <tr>
                    <th>{t.sourceId}</th>
                    <th>{language === "ru" ? "Title" : "Title"}</th>
                    <th>{t.year}</th>
                    <th>{t.docType}</th>
                    <th>{language === "ru" ? "Authority" : "Authority"}</th>
                    <th>{language === "ru" ? "Auth. Method" : "Auth. Method"}</th>
                    <th>{language === "ru" ? "Chunks" : "Chunks"}</th>
                  </tr>
                </thead>
                <tbody>
                  {sourceRows.length === 0 ? (
                    <tr>
                      <td colSpan={7} className="muted">
                        {language === "ru"
                          ? "Источники появятся после выполнения запроса/ингеста."
                          : "Sources will appear after ingest/query responses include metadata."}
                      </td>
                    </tr>
                  ) : (
                    sourceRows.map((row) => (
                      <tr key={row.sourceId}>
                        <td>{row.sourceId}</td>
                        <td>{row.title || row.sourceId}</td>
                        <td>{row.year || "—"}</td>
                        <td>{row.docType || "—"}</td>
                        <td>{Number.isFinite(row.authority) ? row.authority : "—"}</td>
                        <td>{row.authorityMethod || "—"}</td>
                        <td>{row.chunks || "—"}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </article>
        </section>
      ) : null}

      {hasLeftPanel || hasRightPanel ? (
        <main
          className={`grid-layout ${
            hasLeftPanel && !hasRightPanel
              ? "grid-single-left"
              : hasRightPanel && !hasLeftPanel
                ? "grid-single-right"
                : ""
          }`.trim()}
        >
          <section className={`panel ${hasLeftPanel ? "" : "panel-hidden"}`.trim()}>
            {activeTab === "ingest" ? (
              <>
          <SectionTitle title={t.ingestTitle} subtitle={t.ingestSubtitle} />

          <form className="form" onSubmit={onIngestSubmit}>
            <label>
              {t.file}
              <input
                id="ingest-file"
                type="file"
                accept=".txt,.md,.text,.csv,.json,.pdf,.docx"
                onChange={(event) =>
                  setIngestForm((prev) => ({
                    ...prev,
                    file: event.target.files?.[0] || null
                  }))
                }
              />
            </label>

            <div className="row two">
              <label>
                {t.sourceId} *
                <input
                  type="text"
                  value={ingestForm.sourceId}
                  onChange={(event) =>
                    setIngestForm((prev) => ({ ...prev, sourceId: event.target.value }))
                  }
                  placeholder="doc-1"
                />
              </label>

              <label>
                {t.sourceTitle} *
                <input
                  type="text"
                  value={ingestForm.sourceTitle}
                  onChange={(event) =>
                    setIngestForm((prev) => ({ ...prev, sourceTitle: event.target.value }))
                  }
                  placeholder="Medical Source A"
                />
              </label>
            </div>

            <label>
              {t.sourceUrl}
              <input
                type="url"
                value={ingestForm.sourceUrl}
                onChange={(event) =>
                  setIngestForm((prev) => ({ ...prev, sourceUrl: event.target.value }))
                }
                placeholder="https://example.com/source"
              />
            </label>

            <div className="row two">
              <label>
                {t.docType}
                <input
                  type="text"
                  value={ingestForm.sourceDocType}
                  onChange={(event) =>
                    setIngestForm((prev) => ({ ...prev, sourceDocType: event.target.value }))
                  }
                  placeholder="guideline | standard | review | study | web"
                />
              </label>
              <label>
                {t.authority}
                <input
                  type="number"
                  min={0}
                  max={1}
                  step={0.01}
                  value={ingestForm.sourceAuthority}
                  onChange={(event) =>
                    setIngestForm((prev) => ({ ...prev, sourceAuthority: event.target.value }))
                  }
                  placeholder="0.75"
                />
              </label>
            </div>

            <div className="row two">
              <label>
                {t.authorityMethod}
                <select
                  value={ingestForm.authorityMethod}
                  onChange={(event) =>
                    setIngestForm((prev) => ({ ...prev, authorityMethod: event.target.value }))
                  }
                >
                  <option value="manual">manual</option>
                  <option value="heuristic">heuristic</option>
                  <option value="unknown">unknown</option>
                </select>
              </label>
              <label>
                {t.ingestMode}
                <select
                  value={ingestForm.mode}
                  onChange={(event) =>
                    setIngestForm((prev) => ({ ...prev, mode: event.target.value }))
                  }
                >
                  <option value="dedup">{t.modeDedup}</option>
                  <option value="append">{t.modeAppend}</option>
                  <option value="replace">{t.modeReplace}</option>
                </select>
              </label>
            </div>

            <div className="row two">
              <label>
                {t.author}
                <input
                  type="text"
                  value={ingestForm.sourceAuthor}
                  onChange={(event) =>
                    setIngestForm((prev) => ({ ...prev, sourceAuthor: event.target.value }))
                  }
                  placeholder="Author"
                />
              </label>
              <label>
                {t.date}
                <input
                  type="text"
                  value={ingestForm.sourceDate}
                  onChange={(event) =>
                    setIngestForm((prev) => ({ ...prev, sourceDate: event.target.value }))
                  }
                  placeholder={t.datePlaceholder}
                />
                <span className="field-hint">{t.dateHint}</span>
              </label>
            </div>

            <button className="button" type="submit" disabled={ingestLoading}>
              {ingestLoading ? t.uploading : t.ingest}
            </button>
          </form>

          {ingestError ? <p className="error-text">{ingestError}</p> : null}
          {ingestResult ? (
            <div className="result-box">
              <p>
                {t.indexedChunkText}: <strong>{ingestResult.chunks}</strong>
              </p>
              <p>
                added/skipped:{" "}
                <strong>
                  {ingestResult.chunks_added ?? 0} / {ingestResult.chunks_skipped_duplicates ?? 0}
                </strong>
              </p>
              <p>
                {t.totalDocs}: <strong>{ingestResult.indexed_docs_total}</strong>
              </p>
            </div>
          ) : null}
              </>
            ) : null}

          {activeTab === "resolver" ? (
            <>
          <div className="result-box">
            <SectionTitle title={t.resolverSettingsTitle} subtitle={t.resolverSettingsSubtitle} />
            <form className="form" onSubmit={onResolverSave}>
              <div className="row two">
                <label>
                  w_year
                  <input
                    type="number"
                    min={0}
                    max={1}
                    step={0.01}
                    value={resolverForm.wYear}
                    onChange={(event) =>
                      setResolverForm((prev) => ({ ...prev, wYear: event.target.value }))
                    }
                  />
                </label>
                <label>
                  w_doc_type
                  <input
                    type="number"
                    min={0}
                    max={1}
                    step={0.01}
                    value={resolverForm.wDocType}
                    onChange={(event) =>
                      setResolverForm((prev) => ({ ...prev, wDocType: event.target.value }))
                    }
                  />
                </label>
              </div>
              <div className="row two">
                <label>
                  w_authority
                  <input
                    type="number"
                    min={0}
                    max={1}
                    step={0.01}
                    value={resolverForm.wAuthority}
                    onChange={(event) =>
                      setResolverForm((prev) => ({ ...prev, wAuthority: event.target.value }))
                    }
                  />
                </label>
                <label>
                  {t.resolverDelta}
                  <input
                    type="number"
                    min={0}
                    max={1}
                    step={0.01}
                    value={resolverForm.delta}
                    onChange={(event) =>
                      setResolverForm((prev) => ({ ...prev, delta: event.target.value }))
                    }
                  />
                </label>
              </div>
              <p className="field-hint">
                {t.weightsHint}. Σ={weightsSum}
              </p>
              <div className="chips">
                <Badge tone="info">
                  {t.resolverSource}: {resolverSettings?.weights_source || t.na}
                </Badge>
                <Badge>
                  {t.resolverVersion}: {resolverSettings?.weights_version || t.na}
                </Badge>
                <Badge>
                  {t.resolverUpdatedAt}: {formatDateTime(resolverSettings?.updated_at)}
                </Badge>
                <Badge>
                  {t.resolverLastTune}: {formatDateTime(resolverSettings?.last_tune_at)}
                </Badge>
              </div>
              {resolverSettings?.weights_source === "default" ? (
                <p className="field-hint warning-hint">{t.tunedWarning}</p>
              ) : null}
              <button className="button" type="submit" disabled={resolverLoading}>
                {resolverLoading ? t.savingSettings : t.saveSettings}
              </button>
            </form>
            {resolverError ? <p className="error-text">{resolverError}</p> : null}
            {resolverInfo ? <p className="field-hint">{resolverInfo}</p> : null}
          </div>

          <div className="result-box">
            <SectionTitle title={t.tuneTitle} subtitle={t.tuneSubtitle} />
            <form className="form" onSubmit={onTuneSubmit}>
              <label>
                {t.tuneDataset}
                <input
                  id="tune-dataset-file"
                  type="file"
                  accept=".json"
                  onChange={(event) =>
                    setTuneForm((prev) => ({ ...prev, datasetFile: event.target.files?.[0] || null }))
                  }
                />
              </label>
              <div className="row two">
                <label>
                  seed
                  <input
                    type="number"
                    value={tuneForm.seed}
                    onChange={(event) =>
                      setTuneForm((prev) => ({ ...prev, seed: event.target.value }))
                    }
                  />
                </label>
                <label>
                  dev_ratio
                  <input
                    type="number"
                    min={0.05}
                    max={0.95}
                    step={0.05}
                    value={tuneForm.devRatio}
                    onChange={(event) =>
                      setTuneForm((prev) => ({ ...prev, devRatio: event.target.value }))
                    }
                  />
                </label>
              </div>
              <div className="row two">
                <label>
                  step
                  <input
                    type="number"
                    min={0.01}
                    max={0.5}
                    step={0.01}
                    value={tuneForm.step}
                    onChange={(event) =>
                      setTuneForm((prev) => ({ ...prev, step: event.target.value }))
                    }
                  />
                </label>
                <label>
                  delta_step
                  <input
                    type="number"
                    min={0.01}
                    max={0.5}
                    step={0.01}
                    value={tuneForm.deltaStep}
                    onChange={(event) =>
                      setTuneForm((prev) => ({ ...prev, deltaStep: event.target.value }))
                    }
                  />
                </label>
              </div>
              <div className="row two">
                <label>
                  delta_min
                  <input
                    type="number"
                    min={0}
                    max={1}
                    step={0.01}
                    value={tuneForm.deltaMin}
                    onChange={(event) =>
                      setTuneForm((prev) => ({ ...prev, deltaMin: event.target.value }))
                    }
                  />
                </label>
                <label>
                  delta_max
                  <input
                    type="number"
                    min={0}
                    max={1}
                    step={0.01}
                    value={tuneForm.deltaMax}
                    onChange={(event) =>
                      setTuneForm((prev) => ({ ...prev, deltaMax: event.target.value }))
                    }
                  />
                </label>
              </div>
              <button className="button" type="submit" disabled={tuneLoading}>
                {tuneLoading ? t.tuneRunning : t.tuneRun}
              </button>
            </form>
            {tuneError ? <p className="error-text">{tuneError}</p> : null}
            {tuneResult ? (
              <div className="list-item">
                <p>
                  <strong>{t.tuneBest}:</strong>{" "}
                  {JSON.stringify(tuneResult.best_params || {})}
                </p>
                <p>
                  <strong>{t.tuneDev}:</strong>{" "}
                  {JSON.stringify(tuneResult.dev_metrics || {})}
                </p>
                <p>
                  <strong>{t.tuneTest}:</strong>{" "}
                  {JSON.stringify(tuneResult.test_metrics || {})}
                </p>
              </div>
            ) : null}
          </div>
            </>
          ) : null}
        </section>

        <section className={`panel panel-query ${hasRightPanel ? "" : "panel-hidden"}`.trim()}>
          {activeTab === "query" || activeTab === "compare" ? (
            <>
          <SectionTitle title={t.askTitle} subtitle={t.askSubtitle} />

          <form className="form" onSubmit={onQuerySubmit}>
            <label>
              {t.question} *
              <textarea
                rows={3}
                value={queryForm.question}
                onChange={(event) =>
                  setQueryForm((prev) => ({ ...prev, question: event.target.value }))
                }
                placeholder={language === "ru" ? "Вакцина безопасна для взрослых?" : "Is the vaccine safe for adults?"}
              />
            </label>

            <label>
              {t.topK}
              <input
                type="number"
                min={1}
                max={20}
                value={queryForm.topK}
                onChange={(event) =>
                  setQueryForm((prev) => ({
                    ...prev,
                    topK: Number(event.target.value || 1)
                  }))
                }
              />
            </label>

            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={Boolean(queryForm.compareEnabled)}
                onChange={(event) =>
                  setQueryForm((prev) => ({
                    ...prev,
                    compareEnabled: event.target.checked
                  }))
                }
              />
              <span>{t.compareMode}</span>
            </label>

            {queryForm.compareEnabled ? (
              <div className="row two">
                <label>
                  {t.compareModeA}
                  <select
                    value={queryForm.compareModeA}
                    onChange={(event) =>
                      setQueryForm((prev) => ({ ...prev, compareModeA: event.target.value }))
                    }
                  >
                    <option value="full">{t.modeFull}</option>
                    <option value="rag_baseline">{t.modeRagBaseline}</option>
                    <option value="year_only">{t.modeYearOnly}</option>
                    <option value="doc_type_only">{t.modeDocTypeOnly}</option>
                    <option value="no_authority">{t.modeNoAuthority}</option>
                  </select>
                </label>

                <label>
                  {t.compareModeB}
                  <select
                    value={queryForm.compareModeB}
                    onChange={(event) =>
                      setQueryForm((prev) => ({ ...prev, compareModeB: event.target.value }))
                    }
                  >
                    <option value="full">{t.modeFull}</option>
                    <option value="rag_baseline">{t.modeRagBaseline}</option>
                    <option value="year_only">{t.modeYearOnly}</option>
                    <option value="doc_type_only">{t.modeDocTypeOnly}</option>
                    <option value="no_authority">{t.modeNoAuthority}</option>
                  </select>
                </label>
              </div>
            ) : (
              <label>
                {t.runMode}
                <select
                  value={queryForm.mode}
                  onChange={(event) =>
                    setQueryForm((prev) => ({ ...prev, mode: event.target.value }))
                  }
                >
                  <option value="full">{t.modeFull}</option>
                  <option value="rag_baseline">{t.modeRagBaseline}</option>
                  <option value="year_only">{t.modeYearOnly}</option>
                  <option value="doc_type_only">{t.modeDocTypeOnly}</option>
                  <option value="no_authority">{t.modeNoAuthority}</option>
                </select>
              </label>
            )}

            <button className="button" type="submit" disabled={queryLoading}>
              {queryLoading ? t.analyzing : queryForm.compareEnabled ? t.runCompare : t.runQuery}
            </button>
          </form>

          {queryError ? <p className="error-text">{queryError}</p> : null}
            </>
          ) : null}

          {activeTab === "compare" && compareResult ? (
            <div className="query-results">
              <article className="result-box">
                <h3>{t.compareResults}</h3>
                <div className="chips">
                  <Badge tone="info">
                    {t.resolverSnapshot}: w_year={compareResolverSnapshot.weights?.w_year ?? t.na}, w_doc_type=
                    {compareResolverSnapshot.weights?.w_doc_type ?? t.na}, w_authority=
                    {compareResolverSnapshot.weights?.w_authority ?? t.na}, δ={compareResolverSnapshot.delta ?? t.na}
                  </Badge>
                  <Badge>
                    {t.resolverSource}: {compareResolverSnapshot.weights_source || t.na}
                  </Badge>
                  <Badge>
                    {t.weightsVersionShort}: {compareWeightsVersion || compareResolverSnapshot.weights_version || t.na}
                  </Badge>
                  <Badge>
                    {t.datasetVersion}: {compareDatasetVersion || t.na}
                  </Badge>
                </div>
              </article>

              <div className="compare-grid">
                {[
                  { side: "A", mode: compareResult.leftMode, result: compareLeft },
                  { side: "B", mode: compareResult.rightMode, result: compareRight }
                ].map(({ side, mode, result }) => {
                  const localResolution = extractConflictResolution(result);
                  const localRows = extractScoreRows(result);
                  const resolverEnabled = Boolean(result?.components_enabled?.resolver);
                  const localLosers = resolverEnabled ? losingSources(result) : [];
                  const localSources = extractSourceNames(result);
                  const localComponents = componentFlags(result);
                  const localWeights = localResolution?.weights || result?.resolver_settings_effective?.weights || {};
                  const localDelta =
                    localResolution?.delta ?? result?.resolver_settings_effective?.delta ?? t.na;
                  const localDecision = resolverEnabled
                    ? localResolution?.decision || t.unknownDecision
                    : t.disabled;
                  return (
                    <article className="result-box compare-card" key={`cmp-${side}`}>
                      <h3>
                        {side}: {modeLabel(result?.run_mode || mode, t)}
                      </h3>
                      <p>{cleanAnswerText(result?.answer || "") || t.na}</p>
                      <div className="chips">
                        <Badge tone="info">
                          {t.runMode}: {result?.run_mode || mode}
                        </Badge>
                        <Badge tone={conflictsCount(result) > 0 ? "danger" : "success"}>
                          {t.conflictsPresence}: {conflictsCount(result) > 0 ? t.yes : t.no} (
                          {conflictsCount(result)})
                        </Badge>
                        <Badge tone="warn">
                          {t.decision}: {localDecision}
                        </Badge>
                        <Badge tone="info">
                          {t.delta}: {resolverEnabled ? localDelta : t.na}
                        </Badge>
                      </div>
                      <div className="chips">
                        <Badge>
                          w_year={resolverEnabled ? (localWeights?.w_year ?? t.na) : t.na}
                        </Badge>
                        <Badge>
                          w_doc_type={resolverEnabled ? (localWeights?.w_doc_type ?? t.na) : t.na}
                        </Badge>
                        <Badge>
                          w_authority={resolverEnabled ? (localWeights?.w_authority ?? t.na) : t.na}
                        </Badge>
                      </div>
                      <p className="muted">
                        {t.source}: {localSources.join(", ") || t.na}
                      </p>
                      <p className="muted">
                        {t.losingSources}: {localLosers.join(", ") || t.na}
                      </p>
                      <p className="muted">
                        {t.components}: {localComponents.join(", ") || t.na}
                      </p>
                      {Array.isArray(localResolution?.reasons) && localResolution.reasons.length ? (
                        <div>
                          <p className="muted">{t.explanation}:</p>
                          <ul className="flat-list">
                            {localResolution.reasons.map((item, idx) => (
                              <li key={`cmp-reason-${side}-${idx}`}>{item}</li>
                            ))}
                          </ul>
                        </div>
                      ) : null}
                      {resolverEnabled && localRows.length ? (
                        <div className="table-wrap">
                          <table className="score-table">
                            <thead>
                              <tr>
                                <th>{t.source}</th>
                                <th>{t.year}</th>
                                <th>{t.docTypeCol}</th>
                                <th>{t.authorityCol}</th>
                                <th>{t.scoreTotal}</th>
                              </tr>
                            </thead>
                            <tbody>
                              {localRows.map((row) => (
                                <tr key={`cmp-score-${side}-${row.source_id}`}>
                                  <td>{row.source_title || row.source_id}</td>
                                  <td>{row.source_year ?? "-"}</td>
                                  <td>{row.doc_type || "-"}</td>
                                  <td>
                                    {row.authority ?? "-"} ({row.authority_method || "unknown"})
                                  </td>
                                  <td>{row.score ?? "-"}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      ) : null}
                    </article>
                  );
                })}
              </div>
            </div>
          ) : null}

          {(activeTab === "query" || activeTab === "evaluation") && queryResult ? (
            <div className="query-results">
              <article className="result-box">
                <h3>{t.answer}</h3>
                <p>{cleanAnswerText(queryResult.answer)}</p>
                <div className="chips">
                  <Badge tone="info">
                    {t.runMode}: {queryResult.run_mode || queryForm.mode}
                  </Badge>
                  <Badge tone={answerMeta.method === "llm" ? "success" : "warn"}>
                    {t.method}: {answerMeta.method || t.na}
                  </Badge>
                  <Badge tone="info">
                    {t.provider}: {answerMeta.provider || t.na}
                  </Badge>
                  <Badge>
                    {t.model}: {answerMeta.model || t.na}
                  </Badge>
                  {answerMeta.fallback_reason ? (
                    <Badge tone="danger" className="badge-wrap">
                      {t.fallbackReason}: {answerMeta.fallback_reason}
                    </Badge>
                  ) : null}
                </div>
              </article>

              <article className="result-box">
                <h3>{t.resolution}</h3>
                <p>{queryResult.resolution?.summary || t.noSummary}</p>
                <div className="chips">
                  <Badge tone="info">
                    {t.confidence}: {queryResult.resolution?.confidence ?? t.na}
                  </Badge>
                  <Badge tone="warn">
                    {t.conflicts}: {queryResult.resolution?.conflict_count ?? 0}
                  </Badge>
                  <Badge>
                    {t.dominant}: {queryResult.resolution?.dominant_source || t.na}
                  </Badge>
                  <Badge
                    tone={
                      (queryResult.resolution?.method || nliMeta.method) === "llm_nli"
                        ? "success"
                        : "warn"
                    }
                  >
                    {t.method}: {queryResult.resolution?.method || nliMeta.method || t.na}
                  </Badge>
                  <Badge tone="info">
                    {t.pairsTotal}: {queryResult.resolution?.pairs_total ?? nliMeta.pairs_total ?? 0}
                  </Badge>
                  <Badge tone="info">
                    {t.pairsCompared}: {queryResult.resolution?.pairs_compared ?? nliMeta.pairs_compared ?? 0}
                  </Badge>
                  <Badge tone="warn">
                    {t.pairsSkipped}:{" "}
                    {queryResult.resolution?.pairs_skipped_prefilter ?? nliMeta.pairs_skipped_prefilter ?? 0}
                  </Badge>
                </div>
              </article>

              <article className="result-box">
                <h3>{t.conflictResolution}</h3>
                <div className="chips">
                  <Badge tone="warn">
                    {t.decision}: {conflictResolution?.decision || t.na}
                  </Badge>
                  <Badge tone="info">
                    {t.delta}: {conflictResolution?.delta ?? t.na}
                  </Badge>
                  <Badge>
                    {t.resolverSource}: {conflictResolution?.weights_source || queryResult?.tuning_info?.weights_source || t.na}
                  </Badge>
                  <Badge>
                    {t.resolverVersion}: {conflictResolution?.weights_version || queryResult?.tuning_info?.weights_version || t.na}
                  </Badge>
                </div>
                <div className="chips">
                  <Badge>w_year={conflictResolution?.weights?.w_year ?? t.na}</Badge>
                  <Badge>w_doc_type={conflictResolution?.weights?.w_doc_type ?? t.na}</Badge>
                  <Badge>w_authority={conflictResolution?.weights?.w_authority ?? t.na}</Badge>
                </div>
                {Array.isArray(conflictResolution?.reasons) && conflictResolution.reasons.length ? (
                  <div>
                    <p className="muted">{t.reasons}:</p>
                    <ul className="flat-list">
                      {conflictResolution.reasons.map((item, idx) => (
                        <li key={`reason-${idx}`}>{item}</li>
                      ))}
                    </ul>
                  </div>
                ) : null}
                {Array.isArray(conflictResolution?.uncertainties) && conflictResolution.uncertainties.length ? (
                  <div>
                    <p className="muted">{t.uncertainties}:</p>
                    <ul className="flat-list">
                      {conflictResolution.uncertainties.map((item, idx) => (
                        <li key={`unc-${idx}`}>{item}</li>
                      ))}
                    </ul>
                  </div>
                ) : null}
                <h4>{t.scoresBySource}</h4>
                <div className="table-wrap">
                  <table className="score-table">
                    <thead>
                      <tr>
                        <th>{t.source}</th>
                        <th>{t.year}</th>
                        <th>{t.docTypeCol}</th>
                        <th>{t.authorityCol}</th>
                        <th>{t.scoreTotal}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {scoreRows.map((row) => (
                        <tr key={`score-${row.source_id}`}>
                          <td>{row.source_title || row.source_id}</td>
                          <td>{row.source_year ?? "-"}</td>
                          <td>{row.doc_type || "-"}</td>
                          <td>
                            {row.authority ?? "-"} ({row.authority_method || "unknown"})
                          </td>
                          <td>{row.score ?? "-"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </article>

              <article className="result-box">
                <h3>{t.claims} ({claims.length})</h3>
                <div className="chips">
                  <Badge tone={claimsMeta.method === "groq_chat" ? "success" : "warn"}>
                    {t.method}: {claimsMeta.method || t.na}
                  </Badge>
                  <Badge tone="info">
                    {t.provider}: {claimsMeta.provider || t.na}
                  </Badge>
                  <Badge>
                    {t.model}: {claimsMeta.model || t.na}
                  </Badge>
                  <Badge tone="info">
                    {t.docsLlm}: {claimsMeta.docs_llm ?? 0}
                  </Badge>
                  <Badge tone="warn">
                    {t.docsHeuristic}: {claimsMeta.docs_heuristic ?? 0}
                  </Badge>
                </div>
                <div className="list-scroll">
                  {claims.map((item, index) => (
                    <div className="list-item" key={`${item.source_id}-${index}`}>
                      <p>{item.claim}</p>
                      <div className="chips">
                        <Badge>{item.source_id || t.unknownSource}</Badge>
                        <Badge tone={item.method === "groq_chat" ? "success" : "warn"}>
                          {item.method}
                        </Badge>
                        {item.provider && item.provider !== "none" ? (
                          <Badge tone="info">{item.provider}</Badge>
                        ) : null}
                        {item.model ? (
                          <Badge>{item.model}</Badge>
                        ) : null}
                        <Badge tone="info">{t.score} {item.retrieval_score ?? 0}</Badge>
                      </div>
                    </div>
                  ))}
                </div>
              </article>

              <article className="result-box">
                <h3>{t.contradictions} ({contradictions.length})</h3>
                <div className="chips">
                  <Badge tone={nliMeta.method === "llm_nli" ? "success" : "warn"}>
                    {t.method}: {nliMeta.method || t.na}
                  </Badge>
                  <Badge tone="warn">
                    {t.pairsSkipped}: {nliMeta.pairs_skipped_prefilter ?? 0}
                  </Badge>
                  <Badge tone="info">
                    {t.provider}: {nliMeta.provider || t.na}
                  </Badge>
                  <Badge>
                    {t.model}: {nliMeta.model || t.na}
                  </Badge>
                </div>
                <div className="list-scroll">
                  {contradictions.length === 0 ? (
                    <p className="muted">{t.noContradictions}</p>
                  ) : (
                    contradictions.map((item, index) => (
                      <div className="list-item" key={`${item.reason}-${index}`}>
                        <p>
                          <strong>{item.claim_a?.source_id}</strong>: {item.claim_a?.claim}
                        </p>
                        <p>
                          <strong>{item.claim_b?.source_id}</strong>: {item.claim_b?.claim}
                        </p>
                        <div className="chips">
                          <Badge tone="danger">{item.label}</Badge>
                          <Badge tone="warn">{t.score} {item.score}</Badge>
                          <Badge tone={item.method === "llm_nli" ? "success" : "warn"}>
                            {t.method}: {item.method || t.na}
                          </Badge>
                          <Badge>{item.reason}</Badge>
                        </div>
                      </div>
                    ))
                  )}
                </div>
              </article>

              <article className="result-box">
                <h3>{t.rawJson}</h3>
                <pre>{JSON.stringify(queryResult, null, 2)}</pre>
              </article>
            </div>
          ) : null}
        </section>
      </main>
      ) : null}
    </div>
  );
}
